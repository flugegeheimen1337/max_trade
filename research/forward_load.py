"""Load probe for the forward collector. It never opens the live process.

The liquidation windows are read from the tail and stop at the window edge.
A 48-hour deque therefore costs the same as a one-hour deque on the steady
path. Incremental sums were not substituted: the measured cost does not grow
with process age, and a second implementation would risk changing a signal.
"""

from __future__ import annotations

import tempfile
import time
from collections import deque
from pathlib import Path

from research.forward_io import BatchWriter
from research.forward_rules import SymbolState, seconds_to_close


def _sum_cost(length: int, repeats: int = 30) -> float:
    state = SymbolState("BTCUSDT", False)
    state.liq_seconds = deque((second, 1.0) for second in range(length))
    state.liq_side_seconds = deque((second, 0.4, 0.6) for second in range(length))
    state.oi_points = deque((second, 1000.0 + second) for second in range(length))
    second = length
    started = time.perf_counter()
    for _ in range(repeats):
        state._liq_sum(second, 60)
        state._liq_sum(second, 300)
        state._liq_sides(second, 300)
        state._oi_change(second)
    return (time.perf_counter() - started) / repeats * 1000


def _close_cost(symbols: int, seconds: int) -> float:
    states = []
    for index in range(symbols):
        state = SymbolState(f"S{index}", index < 10)
        state.bbo = (100.0, 100.1, 1.0, 1.0)
        state.bbo_fresh = True
        state.bbo_received_ms = None
        state.oi = 1000.0
        states.append(state)
    started = time.perf_counter()
    for second in range(seconds):
        for state in states:
            state.liqs = [("Buy", 1.0), ("Sell", 0.5)] if second % 7 == 0 else []
            state.trades = [("Buy", 12.0)] if second % 3 == 0 else []
            state.close_second(second, sealed_ms=second * 1000 + 20)
    return (time.perf_counter() - started) * 1000


def _spike_cost() -> float:
    state = SymbolState("BTCUSDT", True)
    for second in range(120):
        state.liqs = [("Sell", 1.0)]
        state.close_second(second, sealed_ms=second * 1000)
    state.liqs = [("Sell", 800.0)] * 200
    started = time.perf_counter()
    state.close_second(120, sealed_ms=120_000)
    return (time.perf_counter() - started) * 1000


def _gzip_append() -> dict:
    folder = Path(tempfile.mkdtemp(prefix="forward-load-"))
    path = folder / "state.jsonl.gz"
    writer = BatchWriter()
    line = "".join(
        f'{{"s":"S{index}","t":0,"fresh":true,"bid":1.{index},"ask":2.{index}}}\n' for index in range(40)
    )
    def batch(stamp: int) -> float:
        started = time.perf_counter()
        writer.put(path, line.replace('"t":0', f'"t":{stamp}'))
        writer.drain()
        return (time.perf_counter() - started) * 1000
    first = [batch(index) for index in range(8)]
    for index in range(8, 80):
        batch(index)
    last = [batch(index) for index in range(80, 88)]
    return {
        "first_ms": sum(first) / len(first),
        "last_ms": sum(last) / len(last),
        "bytes": path.stat().st_size,
    }


def _queue_puts() -> float:
    folder = Path(tempfile.mkdtemp(prefix="forward-queue-"))
    path = folder / "plain.jsonl"
    writer = BatchWriter()
    started = time.perf_counter()
    for index in range(1000):
        writer.put(path, f'{{"n":{index}}}\n')
    puts_ms = (time.perf_counter() - started) * 1000
    writer.drain()
    return puts_ms


def probe() -> dict:
    """One offline pass. Paths are temporary. The live collector is not used."""
    hour = _sum_cost(3600)
    day = _sum_cost(25 * 3600)
    two = _sum_cost(48 * 3600)
    expire, flush = seconds_to_close(100, 160)
    return {
        "sum_1h_ms": hour,
        "sum_25h_ms": day,
        "sum_48h_ms": two,
        "close_40x30_ms": _close_cost(40, 30),
        "spike_ms": _spike_cost(),
        "gzip": _gzip_append(),
        "queue_puts_ms": _queue_puts(),
        "expire_through": expire,
        "flush_through": flush,
        "incremental_sums": False,
    }
