"""Disk and trade-id index for the forward collector.

The receive loop must not open a file per trade. A background thread batches
the lines. The id index is a bloom filter plus sqlite, so a busy day does not
keep every trade id as a Python string.
"""

from __future__ import annotations

import queue
import sqlite3
import threading
import time
import zlib
from collections import deque
from pathlib import Path


class Bloom:
    def __init__(self, bits: int = 1 << 28, hashes: int = 6) -> None:
        self.bits = bits
        self.hashes = hashes
        self.words = bytearray((bits + 7) // 8)

    def _indexes(self, key: str) -> list[int]:
        raw = key.encode()
        first = zlib.crc32(raw) & 0xFFFFFFFF
        second = (zlib.adler32(raw) | 1) & 0xFFFFFFFF
        return [(first + i * second) % self.bits for i in range(self.hashes)]

    def add(self, key: str) -> None:
        for index in self._indexes(key):
            self.words[index // 8] |= 1 << (index % 8)

    def maybe(self, key: str) -> bool:
        return all(self.words[index // 8] & (1 << (index % 8)) for index in self._indexes(key))


class TradeIndex:
    """Exact id memory for one UTC day. A new id is kept. A repeat is rejected."""

    def __init__(self, folder: Path, day: str) -> None:
        self.folder = folder
        self.day = day
        self.bloom = Bloom()
        self.recent: set[str] = set()
        self.recent_order: deque[str] = deque()
        self.lock = threading.Lock()
        self.db_path = folder / f"{day}.sqlite"
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY) WITHOUT ROWID")
        self.pending: list[str] = []
        self._load()

    def _load(self) -> None:
        ids_path = self.folder / f"{self.day}.ids"
        stamp_path = self.folder / f"{self.day}.idstamp"
        for (trade_id,) in self.conn.execute("SELECT id FROM ids"):
            self.bloom.add(trade_id)
        imported = int(stamp_path.read_text(encoding="utf-8").strip() or "0") if stamp_path.exists() else 0
        if not ids_path.exists():
            return
        size = ids_path.stat().st_size
        if imported > size:
            imported = 0
        chunk: list[tuple[str, ...]] = []
        seen = 0
        with ids_path.open("rb") as handle:
            if imported:
                handle.seek(imported - 1)
                if handle.read(1) != b"\n":
                    handle.readline()
            else:
                handle.seek(0)
            while True:
                raw = handle.readline()
                if not raw:
                    break
                trade_id = raw.decode("utf-8", errors="ignore").strip()
                if not trade_id:
                    continue
                self.bloom.add(trade_id)
                chunk.append((trade_id,))
                seen += 1
                if seen % 1_000_000 == 0:
                    print(f"id index {self.day} {seen}", flush=True)
                if len(chunk) >= 20_000:
                    self.conn.executemany("INSERT OR IGNORE INTO ids(id) VALUES (?)", chunk)
                    self.conn.commit()
                    chunk = []
        if chunk:
            self.conn.executemany("INSERT OR IGNORE INTO ids(id) VALUES (?)", chunk)
        self.conn.commit()
        stamp_path.write_text(str(size), encoding="utf-8")

    def seen(self, trade_id: str) -> bool:
        """Return True when this id was already stored. A new id is remembered."""
        with self.lock:
            if trade_id in self.recent:
                return True
            if self.bloom.maybe(trade_id):
                row = self.conn.execute("SELECT 1 FROM ids WHERE id = ?", (trade_id,)).fetchone()
                if row is not None:
                    return True
            self.recent.add(trade_id)
            self.recent_order.append(trade_id)
            self.bloom.add(trade_id)
            self.pending.append(trade_id)
            if len(self.recent_order) > 200_000:
                self.recent.discard(self.recent_order.popleft())
            return False

    def _flush_pending(self) -> None:
        if not self.pending:
            return
        self.conn.executemany("INSERT OR IGNORE INTO ids(id) VALUES (?)", [(item,) for item in self.pending])
        self.pending.clear()
        self.conn.commit()

    def remember_existing(self, trade_id: str) -> None:
        """Index an id already on disk. A bloom hit is checked in sqlite.

        A bloom false positive must not drop the id. INSERT OR IGNORE keeps
        one row when the same id is remembered twice.
        """
        with self.lock:
            if self.bloom.maybe(trade_id):
                row = self.conn.execute("SELECT 1 FROM ids WHERE id = ?", (trade_id,)).fetchone()
                if row is not None:
                    return
            self.bloom.add(trade_id)
            self.pending.append(trade_id)

    def commit(self) -> None:
        with self.lock:
            self._flush_pending()

    def close(self) -> None:
        with self.lock:
            self._flush_pending()
            self.conn.close()


class BatchWriter:
    """Append lines off the receive thread. drain() waits until they are on disk."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self.disk_ms: deque[float] = deque(maxlen=200)
        self._thread = threading.Thread(target=self._loop, name="forward-writer", daemon=True)
        self._thread.start()

    def put(self, path: Path, line: str) -> None:
        self._queue.put((str(path), line))

    def drain(self) -> None:
        event = threading.Event()
        self._queue.put(event)
        event.wait()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            rows = []
            events = []
            pending = [item]
            while True:
                try:
                    pending.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for piece in pending:
                if isinstance(piece, threading.Event):
                    events.append(piece)
                else:
                    rows.append(piece)
            try:
                if rows:
                    started = time.perf_counter()
                    grouped: dict[str, list[str]] = {}
                    for path, line in rows:
                        grouped.setdefault(path, []).append(line)
                    for path, lines in grouped.items():
                        target = Path(path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        opener = gzip_open if target.name.endswith(".gz") else open
                        with opener(target, "at", encoding="utf-8") as handle:
                            handle.write("".join(lines))
                    self.disk_ms.append((time.perf_counter() - started) * 1000)
            except Exception as error:
                print(f"forward writer {error!r}", flush=True)
            for event in events:
                event.set()


def gzip_open(path, mode, encoding):
    import gzip
    return gzip.open(path, mode, encoding=encoding)
