"""Read a JSONL tail without guessing the encoding.

json.loads on bytes detects UTF-32 when the buffer starts with NUL. A torn
tail whose length is not a multiple of four then raises UnicodeDecodeError,
which is not a JSONDecodeError. Callers decode as UTF-8 themselves.

A torn tail is copied aside before the live file is cut back to the last
newline. A complete damaged line stays in the source file and is also
recorded in a quarantine sidecar. It is not indexed and not dropped quietly.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def decode_line(raw: bytes) -> tuple[str, dict | None, str]:
    """Classify one readline buffer.

    record: a complete JSON object.
    incomplete: no newline, or only NUL or blank padding. Not a record.
    undecodable: a complete line that is not UTF-8.
    invalid: a complete UTF-8 line that is not a JSON object.
    """
    if not raw.endswith(b"\n"):
        return "incomplete", None, "no newline"
    body = raw[:-1]
    if body.endswith(b"\r"):
        body = body[:-1]
    if body.strip(b"\x00 \t") == b"":
        return "incomplete", None, "null padding"
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as error:
        return "undecodable", None, f"utf-8:{error.start}:{error.reason}"
    if not text.strip():
        return "incomplete", None, "blank"
    try:
        item = json.loads(text)
    except json.JSONDecodeError as error:
        return "invalid", None, error.msg
    if not isinstance(item, dict):
        return "invalid", None, "not an object"
    return "record", item, ""


def _last_newline(path: Path) -> int:
    size = path.stat().st_size
    chunk = 1024 * 1024
    with path.open("rb") as handle:
        pos = size
        while pos > 0:
            take = min(chunk, pos)
            pos -= take
            handle.seek(pos)
            block = handle.read(take)
            found = block.rfind(b"\n")
            if found >= 0:
                return pos + found
    return -1


def _sidecar(path: Path) -> Path:
    candidate = path.with_name(path.name + ".torn")
    index = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.torn.{index}")
        index += 1
    return candidate


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def last_record_received_ms(path: Path) -> int | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - 65536))
        chunk = handle.read()
    if not chunk.endswith(b"\n"):
        return None
    lines = chunk.splitlines()
    if not lines:
        return None
    kind, item, _detail = decode_line(lines[-1] + b"\n")
    if kind != "record" or item is None:
        return None
    received = item.get("received")
    if isinstance(received, bool) or not isinstance(received, (int, float)):
        return None
    return int(received)


def recover_tail(path: Path) -> dict:
    """Save bytes after the last newline, then truncate only if the copy matches.

    A NUL run with no newline would be read together with the next good line.
    The live file has to end on a newline before new trades are appended.
    """
    report = {
        "path": str(path),
        "torn": False,
        "bytes": 0,
        "saved": None,
        "sha256": None,
        "truncated": False,
        "last_received_ms": None,
    }
    if not path.exists() or path.stat().st_size == 0:
        return report
    size = path.stat().st_size
    newline = _last_newline(path)
    tail_at = 0 if newline < 0 else newline + 1
    if tail_at >= size:
        report["last_received_ms"] = last_record_received_ms(path)
        return report
    with path.open("rb") as handle:
        handle.seek(tail_at)
        tail = handle.read(size - tail_at)
    digest = hashlib.sha256(tail).hexdigest()
    saved = _sidecar(path)
    saved.write_bytes(tail)
    _fsync(saved)
    if saved.read_bytes() != tail or hashlib.sha256(saved.read_bytes()).hexdigest() != digest:
        raise RuntimeError("torn tail copy does not match; live file left intact")
    meta = path.with_name(saved.name + ".json")
    meta.write_text(json.dumps({
        "offset": tail_at,
        "bytes": len(tail),
        "sha256": digest,
        "source": path.name,
    }) + "\n", encoding="utf-8")
    with path.open("r+b") as handle:
        handle.truncate(tail_at)
        handle.flush()
        os.fsync(handle.fileno())
    report.update(torn=True, bytes=len(tail), saved=str(saved), sha256=digest, truncated=True)
    report["last_received_ms"] = last_record_received_ms(path)
    return report


def scan_jsonl(path: Path, offset: int, on_line) -> int:
    """Visit complete lines from offset. Return the offset to resume from.

    An incomplete tail is not passed to on_line and is not included in the
    returned offset, so the next start reads it again after it is finished.
    """
    size = path.stat().st_size
    if offset < 0 or offset > size:
        offset = 0
    with path.open("rb") as handle:
        if offset:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":
                handle.readline()
        while True:
            start = handle.tell()
            raw = handle.readline()
            if not raw:
                return start
            kind, item, detail = decode_line(raw)
            if kind == "incomplete" and not raw.endswith(b"\n"):
                return start
            on_line(kind, item, detail, start, raw)


def append_quarantine(path: Path, kind: str, start: int, raw: bytes, detail: str) -> Path:
    """Record a complete damaged line. The source file is not modified."""
    dest = path.with_name(path.name + ".quarantine")
    row = {
        "kind": kind,
        "offset": start,
        "length": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "detail": detail,
        "source": path.name,
    }
    with dest.open("ab") as handle:
        handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        handle.write(raw if raw.endswith(b"\n") else raw + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return dest
