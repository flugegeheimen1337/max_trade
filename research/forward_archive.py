"""Move a finished day's lines into a zstd parquet file.

The parquet column is the original line, so the archive can be turned back into
the same bytes. The source is deleted only after that check passes. Today's
file is left alone because it is still being written.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

SOURCES = (
    ("forward/trades", "forward-trades"),
    ("forward/signals", "forward-signals"),
    ("forward/outcomes", "forward-outcomes"),
    ("forward/state", "forward-state"),
    ("tape", "tape"),
    ("book", "book"),
)


def _lines(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line:
                yield line


def archive_path(root: Path, stored: str) -> Path:
    text = stored.replace("\\", "/")
    marker = "/archive/"
    index = text.rfind(marker)
    if index >= 0:
        return root / text[index + 1:]
    return root / stored


def restored_sha256(path: Path) -> tuple[int, str]:
    import pyarrow.parquet as pq

    digest = hashlib.sha256()
    rows = 0
    for group in pq.ParquetFile(path).iter_batches(columns=["line"]):
        for line in group.column(0).to_pylist():
            digest.update(line.encode())
            rows += 1
    return rows, digest.hexdigest()


def restore_file(parquet: Path, dest: Path, expected_sha: str) -> dict:
    """Write the original lines back. The destination is kept only if the hash matches."""
    import pyarrow.parquet as pq

    digest = hashlib.sha256()
    rows = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for group in pq.ParquetFile(parquet).iter_batches(columns=["line"]):
            for line in group.column(0).to_pylist():
                digest.update(line.encode())
                handle.write(line + "\n")
                rows += 1
    actual = digest.hexdigest()
    if actual != expected_sha:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"restore hash mismatch for {parquet.name}")
    temporary.replace(dest)
    return {"rows": rows, "sha256": actual}


def check_manifest(root: Path) -> list[dict]:
    manifest = root / "archive" / "manifest.jsonl"
    checked = []
    if not manifest.exists():
        return checked
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        path = archive_path(root, str(item.get("archive") or ""))
        if not path.is_file():
            checked.append({"archive": path.name, "rows": 0, "ok": False})
            continue
        rows, digest = restored_sha256(path)
        checked.append({
            "archive": path.name,
            "rows": rows,
            "ok": rows == item.get("rows") and digest == item.get("sha256"),
        })
    return checked


def archive_file(src: Path, dest: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    rows = 0
    writer = None
    batch: list[str] = []

    def flush() -> None:
        nonlocal writer, batch
        table = pa.table({"line": pa.array(batch, type=pa.string())})
        if writer is None:
            writer = pq.ParquetWriter(dest, table.schema, compression="zstd", compression_level=3)
        writer.write_table(table)
        batch = []

    for line in _lines(src):
        digest.update(line.encode())
        batch.append(line)
        rows += 1
        if len(batch) >= 20_000:
            flush()
    if batch:
        flush()
    if writer is None:
        empty = pa.table({"line": pa.array([], type=pa.string())})
        pq.write_table(empty, dest, compression="zstd", compression_level=3)
    else:
        writer.close()
    check = hashlib.sha256()
    restored = 0
    for group in pq.ParquetFile(dest).iter_batches(columns=["line"]):
        for line in group.column(0).to_pylist():
            check.update(line.encode())
            restored += 1
    if restored != rows or check.digest() != digest.digest():
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"archive mismatch for {src.name}")
    return {"source": src.name, "archive": str(dest), "rows": rows, "sha256": digest.hexdigest()}


def completed(root: Path, today: str) -> list[tuple[Path, Path]]:
    found = []
    for relative, folder in SOURCES:
        source = root / relative
        if not source.exists():
            continue
        for path in sorted(source.iterdir()):
            if not path.is_file() or path.name[:10] >= today:
                continue
            if not (path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz")):
                continue
            found.append((path, root / "archive" / folder / f"{path.name[:10]}.parquet"))
    return found


def archive_completed(root: Path, today: str | None = None) -> list[dict]:
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    done = []
    manifest = root / "archive" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    for src, dest in completed(root, today):
        if dest.exists():
            dest.unlink()
        info = archive_file(src, dest)
        src.unlink()
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(info) + "\n")
        done.append(info)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive finished collector files. No scoring.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        failed = False
        for info in check_manifest(args.root):
            print(f"{info['archive']} {info['rows']} {'ok' if info['ok'] else 'mismatch'}")
            failed = failed or not info["ok"]
        return 1 if failed else 0
    for info in archive_completed(args.root):
        print(f"{info['source']} {info['rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
