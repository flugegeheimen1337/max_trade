"""Public Bybit collector for the forward study.

Three sockets. Trades, liquidations and tickers share one. orderbook.1 for all
forty symbols has its own socket. orderbook.50 stays on the ten depth names.
Disk writes are batched off the receive loop. Raw pushes are not stored. One
state row per symbol is written each receipt-second. No keys and no orders.

Quote freshness is unchanged: a quote older than three seconds is not a fill,
and a missing second is not filled from a later quote. Depth, trades and the
ticker on a second are only messages received before that second ended. The
row keeps the exchange stamp, the local receive time and the seal time apart.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from research.coverage_gap import GAP_REASON, TORN_REASON, note_collection_gap, note_resume
from research.forward_io import BatchWriter, TradeIndex
from research.jsonl_recover import append_quarantine, recover_tail, scan_jsonl
from research.forward_rules import (
    BUCKET_SECONDS,
    DEPTH_SYMBOLS,
    UNIVERSE,
    SymbolState,
    apply_levels,
    depth_notionals,
    level1_update,
    note_prices,
    QUALITY_WINDOW_2_START,
    quality_window_end,
    ready,
    seconds_to_close,
)

HYPOTHESES = (
    "liquidation_cascade", "liquidation_exhaustion", "book_imbalance", "microprice_deviation",
    "spread_recovery", "liquidity_recovery", "large_trade_impact", "oi_liquidation",
)

URL = "wss://stream.bybit.com/v5/public/linear"
PERIOD = "iteration-24.5"
VOL_BINS = (("calm", 0.0001), ("1bp", 0.0005), ("5bp", 0.002), ("20bp", 10.0))


def _num(value):
    if value in (None, ""):
        return None
    return float(value)


def _data(message: dict) -> dict:
    data = message.get("data")
    if isinstance(data, list):
        return data[0] if data else {}
    return data or {}


class Recorder:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.states = {symbol: SymbolState(symbol, symbol in DEPTH_SYMBOLS) for symbol in UNIVERSE}
        self.books = {
            symbol: {"bids": {}, "asks": {}, "ready": False, "last": 0.0, "resets": 0, "u": None, "sequence_gaps": 0}
            for symbol in DEPTH_SYMBOLS
        }
        self.pending: list[dict] = []
        self.started = int(time.time())
        self.last_closed = self.started - 1
        self._writer = BatchWriter()
        self.sync_io = True
        self._index: TradeIndex | None = None
        self._id_day: str | None = None
        self.lags: deque[int] = deque(maxlen=2000)
        self.gateway_ms: deque[int] = deque(maxlen=2000)
        self.match_ms: deque[int] = deque(maxlen=2000)
        self.queue_ms: deque[int] = deque(maxlen=2000)
        self.process_ms: deque[int] = deque(maxlen=2000)
        self.queue_hwm = {"market": 0, "bbo": 0, "depth": 0}
        self.reconnects = {"market": 0, "bbo": 0, "depth": 0}
        self.messages = {"market": 0, "bbo": 0, "depth": 0}
        self.duplicates = 0
        self.bbo_u: dict[str, int] = {}
        self.bbo_same_update: dict[str, int] = {}
        self.gaps = 0
        self.late_seconds = 0
        self.stale_gaps = 0
        self.last_trade: dict[str, int] = {}
        now = time.time()
        self.last_rx = {"market": now, "book": now, "bbo": now, "depth": now}
        self.stalls = {"market": 0, "book": 0, "bbo": 0, "depth": 0}
        self.stall_open = {"market": False, "book": False, "bbo": False, "depth": False}
        self.hourly: dict[str, dict[int, dict[str, int]]] = {}
        self.volatility = {
            symbol: {name: {"seconds": 0, "fresh": 0} for name, _ in VOL_BINS}
            for symbol in ("BTCUSDT", "ETHUSDT")
        }
        self.outcomes: dict[str, int] = {name: 0 for name in HYPOTHESES}
        self.buckets: dict[str, set[int]] = {name: set() for name in HYPOTHESES}
        self.signals = dict(self.outcomes)
        self.announced: set[str] = set()
        self.last_status = -1
        self.last_status_at = 0.0
        self.quarantined = 0
        self._gap = False
        self._resumed = True
        self._coverage_loaded = False
        self.out.mkdir(parents=True, exist_ok=True)
        self._restore()

    def market(self, message: dict, received: float) -> None:
        self._note_resume(received)
        self.last_rx["market"] = received
        self.stall_open["market"] = False
        self.messages["market"] += 1
        topic = str(message.get("topic") or "")
        if topic.startswith("publicTrade.") or topic.startswith("allLiquidation."):
            self._prints(message, received, liquidation=topic.startswith("allLiquidation."))
        elif topic.startswith("tickers."):
            self._ticker(message, received)
        if self.sync_io:
            self.drain()

    def book(self, message: dict, received: float) -> None:
        self._note_resume(received)
        self.last_rx["book"] = received
        self.stall_open["book"] = False
        topic = str(message.get("topic") or "")
        parts = topic.split(".")
        if len(parts) != 3 or parts[0] != "orderbook":
            return
        level, symbol = parts[1], parts[2]
        data = _data(message)
        if level == "1" and symbol in self.states:
            decision = level1_update(self.bbo_u.get(symbol), data.get("u"))
            if decision == "ignore":
                return
            if decision == "same":
                self.bbo_same_update[symbol] = self.bbo_same_update.get(symbol, 0) + 1
            if data.get("u") is not None:
                self.bbo_u[symbol] = int(data["u"])
            bids = data.get("b") or []
            asks = data.get("a") or []
            if bids and asks:
                self.states[symbol].on_bbo(
                    float(bids[0][0]), float(asks[0][0]), float(bids[0][1]), float(asks[0][1]),
                    int(received * 1000), _num(message.get("ts")), _num(message.get("cts")),
                )
            if self.sync_io:
                self.drain()
            return
        if level != "50" or symbol not in self.books:
            return
        stored = self.books[symbol]
        update_id = data.get("u")
        snapshot = message.get("type") == "snapshot" or update_id == 1
        if not snapshot:
            previous = stored.get("u")
            continuous = previous is not None and update_id is not None and int(update_id) == int(previous) + 1
            if not stored["ready"] or not continuous:
                if stored["ready"]:
                    stored["sequence_gaps"] += 1
                    stored["ready"] = False
                    stored["bids"] = {}
                    stored["asks"] = {}
                    stored["u"] = None
                return
        elif stored["ready"]:
            stored["resets"] += 1
        stored["bids"] = apply_levels(stored["bids"], data.get("b") or [], snapshot)
        stored["asks"] = apply_levels(stored["asks"], data.get("a") or [], snapshot)
        stored["ready"] = True
        stored["last"] = received
        if update_id is not None:
            stored["u"] = int(update_id)
        if stored["ready"] and symbol in self.states:
            self.states[symbol].on_depth(
                depth_notionals(stored["bids"], stored["asks"]), int(received * 1000),
            )
        if self.sync_io:
            self.drain()

    def _prints(self, message: dict, received: float, liquidation: bool) -> None:
        for item in message.get("data") or []:
            if not isinstance(item, dict):
                continue
            symbol = item.get("s") or str(message.get("topic")).split(".")[-1]
            state = self.states.get(symbol)
            if state is None:
                continue
            price = _num(item.get("p"))
            size = _num(item.get("v"))
            if price is None or size is None:
                continue
            notional = price * size
            side = item.get("S")
            stamp = item.get("T")
            if liquidation:
                state.on_liquidation(str(side), notional, int(received * 1000))
                continue
            trade_id = item.get("i")
            trade_key = str(trade_id) if trade_id else None
            if trade_key and self._trade_seen(trade_key):
                self.duplicates += 1
                continue
            if stamp is not None:
                previous = self.last_trade.get(symbol)
                current = int(stamp)
                if previous is not None and (current < previous or current - previous > 300_000):
                    self.gaps += 1
                self.last_trade[symbol] = current
            state.on_trade(str(side), notional, int(received * 1000))
            self._append("trades", {"s": symbol, "side": side, "notional": notional, "t": stamp,
                                    "received": int(received * 1000), "id": trade_id})
            if trade_key:
                self._writer.put(self._id_path(), trade_key + "\n")

    def _ticker(self, message: dict, received: float) -> None:
        data = _data(message)
        symbol = data.get("symbol")
        state = self.states.get(symbol)
        if state is None:
            return
        bid = _num(data.get("bid1Price"))
        ask = _num(data.get("ask1Price"))
        # The level-1 book is the BBO used for signals. A ticker quote only fills a gap.
        if state.bbo is None and bid and ask:
            state.on_bbo(bid, ask, _num(data.get("bid1Size")) or 0.0, _num(data.get("ask1Size")) or 0.0,
                         int(received * 1000))
        state.on_ticker(_num(data.get("markPrice")), _num(data.get("indexPrice")),
                        _num(data.get("openInterest")), _num(data.get("fundingRate")),
                        _num(data.get("nextFundingTime")), int(received * 1000))

    def flush(self, second: int, *, persist: bool = True) -> None:
        sealed_ms = int(time.time() * 1000)
        rows = []
        new_signals = []
        for symbol, state in self.states.items():
            row, signals = state.close_second(second, sealed_ms=sealed_ms)
            self._note_cover(symbol, second, getattr(state, "last_cover", {}))
            rows.append(row)
            new_signals.extend(signals)
        path = self.out / "state" / f"{datetime.fromtimestamp(second, UTC):%Y-%m-%d}.jsonl.gz"
        blob = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        self._writer.put(path, blob)
        by_symbol = {row["s"]: row for row in rows}
        done_all = []
        still = []
        # Prices are applied per symbol inside note_prices by filtering.
        for symbol, row in by_symbol.items():
            mine = [item for item in self.pending if item["symbol"] == symbol]
            others = [item for item in self.pending if item["symbol"] != symbol]
            quote = {
                "bid": row["bid"], "ask": row["ask"], "mid": row["mid"], "spread": row["spread_bps"],
                "depth": {"bid10": row["bid10"], "ask10": row["ask10"]}, "age_ms": row["age_ms"],
                "funding": row["funding"], "next_funding": row["next_funding"],
            }
            done, rest = note_prices(mine, second, quote)
            done_all.extend(done)
            still.extend(rest)
            still.extend(others)
            self.pending = still
            still = []
        self.pending.extend(new_signals)
        for item in new_signals:
            self.signals[item["hypothesis"]] += 1
            self._append("signals", {key: item[key] for key in
                                      ("hypothesis", "symbol", "signal_second", "direction", "ref_second", "due_second")})
        for item in done_all:
            self._outcome(item, second)
        if persist:
            self._persist()
        if self.sync_io:
            self.drain()

    def _outcome(self, item: dict, second: int) -> None:
        gap = bool(item.get("gap")) or item.get("ref_bid") is None or item.get("out_bid") is None
        name = item["hypothesis"]
        if not gap:
            self.outcomes[name] += 1
            self.buckets[name].add(int(item["signal_second"]) // BUCKET_SECONDS)
        else:
            self.stale_gaps += 1
        payload = {
            "hypothesis": name, "symbol": item["symbol"],
            "signal_second": item["signal_second"], "direction": item["direction"],
            "ref_second": item["ref_second"], "due_second": item["due_second"],
            "ref_bid": item.get("ref_bid"), "ref_ask": item.get("ref_ask"),
            "out_bid": item.get("out_bid"), "out_ask": item.get("out_ask"),
            "ref_mid": item.get("ref_mid"), "out_mid": item.get("out_mid"),
            "ref_age_ms": item.get("ref_age_ms"), "out_age_ms": item.get("out_age_ms"),
            "funding": item.get("funding"), "next_funding": item.get("next_funding"),
            "ref_spread": item.get("ref_spread"), "out_spread": item.get("out_spread"),
            "ref_depth": item.get("ref_depth"), "out_depth": item.get("out_depth"),
            "bucket": int(item["signal_second"]) // BUCKET_SECONDS,
            "gap": gap, "gap_reason": item.get("gap_reason"),
        }
        payload.update(item.get("extra") or {})
        self._append("outcomes", payload)
        if (not gap and name not in self.announced
                and ready(self.started, second, len(self.buckets[name]), name)):
            self.announced.add(name)
            self._append_raw("ready.jsonl", {
                "hypothesis": name, "second": second, "buckets": len(self.buckets[name]),
                "raw_outcomes": self.outcomes[name], "profitability": "not_evaluated",
                "evaluation": "blocked_until_quality_audit",
                "quality_period": PERIOD,
                "quality_window_end": quality_window_end(),
            })

    def write_status(self) -> None:
        def pct(values: deque[int], q: float) -> int | None:
            if not values:
                return None
            ordered = sorted(values)
            return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]
        import os
        import resource
        self._note_trade_offset()
        self._write_coverage()
        status = {
            "started": self.started,
            "quality_period": PERIOD,
            "asof": int(time.time()),
            "reconnects": self.reconnects,
            "messages": self.messages,
            "duplicate_trade_ids": self.duplicates,
            "bbo_same_update": self.bbo_same_update,
            "trade_gaps_or_reversals": self.gaps,
            "socket_stalls": self.stalls,
            "late_seconds": self.late_seconds,
            "quote_gaps": self.stale_gaps,
            "lag_ms": {"p50": pct(self.lags, 0.5), "p95": pct(self.lags, 0.95), "max": max(self.lags) if self.lags else None},
            "latency_ms": {
                "gateway": {"p50": pct(self.gateway_ms, 0.5), "p95": pct(self.gateway_ms, 0.95)},
                "match": {"p50": pct(self.match_ms, 0.5), "p95": pct(self.match_ms, 0.95)},
                "queue": {"p50": pct(self.queue_ms, 0.5), "p95": pct(self.queue_ms, 0.95)},
                "process": {"p50": pct(self.process_ms, 0.5), "p95": pct(self.process_ms, 0.95)},
                "disk": {"p50": pct(self._writer.disk_ms, 0.5), "p95": pct(self._writer.disk_ms, 0.95)},
            },
            "queue_high_water": self.queue_hwm,
            "signals": self.signals,
            "outcomes": self.outcomes,
            "buckets": {name: len(values) for name, values in self.buckets.items()},
            "ready": sorted(self.announced),
            "coverage": {symbol: {"seconds": state.seconds, "fresh_bbo": state.fresh_bbo_seconds,
                                  "invalid_sides": state.invalid_sides}
                         for symbol, state in self.states.items()},
            "book_resets": {symbol: book["resets"] for symbol, book in self.books.items()},
            "book_sequence_gaps": {symbol: book["sequence_gaps"] for symbol, book in self.books.items()},
            "volatility_fresh": self.volatility,
            "mids": {symbol: None if state.bbo is None else (state.bbo[0] + state.bbo[1]) / 2
                     for symbol, state in self.states.items()},
            "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "rss_current_mb": _current_rss_mb(),
            "pid": os.getpid(),
            "quarantined_lines": self.quarantined,
        }
        (self.out / "status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")
        self._note_latency(pct)

    def _note_latency(self, pct) -> None:
        """One minute of latency for the new window. Older periods are not appended."""
        now = int(time.time())
        if now < QUALITY_WINDOW_2_START:
            return
        folder = self.out / "quality"
        folder.mkdir(parents=True, exist_ok=True)
        row = {
            "t": now,
            "gateway_p50": pct(self.gateway_ms, 0.5),
            "gateway_p95": pct(self.gateway_ms, 0.95),
            "gateway_p99": pct(self.gateway_ms, 0.99),
            "queue_p50": pct(self.queue_ms, 0.5),
            "queue_p95": pct(self.queue_ms, 0.95),
            "process_p50": pct(self.process_ms, 0.5),
            "disk_p50": pct(self._writer.disk_ms, 0.5),
            "disk_p95": pct(self._writer.disk_ms, 0.95),
        }
        with (folder / f"latency-{PERIOD}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def _commit_loop(self) -> None:
        while True:
            time.sleep(2)
            index = self._index
            if index is None:
                continue
            try:
                index.commit()
            except Exception as error:
                print(f"trade index commit {error!r}", flush=True)

    def expire(self, start: int, end: int) -> None:
        """A late clock missed those seconds. Do not fill them with a later quote."""
        if end < start:
            return
        self.late_seconds += end - start + 1
        done = []
        still = []
        for item in self.pending:
            missed_exit = start <= item["due_second"] <= end
            missed_entry = item.get("ref_bid") is None and start <= item["ref_second"] <= end
            if missed_exit or missed_entry:
                item["gap"] = True
                item["gap_reason"] = "late"
                done.append(item)
            else:
                still.append(item)
        self.pending = still
        for item in done:
            self._outcome(item, end)
        self._persist()

    def _persist(self) -> None:
        (self.out / "pending.json").write_text(json.dumps(self.pending) + "\n", encoding="utf-8")
        (self.out / "buckets.json").write_text(
            json.dumps({name: sorted(values) for name, values in self.buckets.items()}) + "\n", encoding="utf-8")

    def _restore(self) -> None:
        status_path = self.out / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("started"):
                self.started = int(status["started"])
            for name, count in (status.get("outcomes") or {}).items():
                if name in self.outcomes:
                    self.outcomes[name] = int(count)
            for name, count in (status.get("signals") or {}).items():
                if name in self.signals:
                    self.signals[name] = int(count)
            self.stale_gaps = int(status.get("quote_gaps") or 0)
            self.late_seconds = int(status.get("late_seconds") or 0)
            asof = int(status.get("asof") or 0)
            if asof and int(time.time()) - asof > 3:
                self._gap = True
                self.last_closed = asof
            for name, count in (status.get("socket_stalls") or {}).items():
                if name in self.stalls:
                    self.stalls[name] = int(count)
        pending_path = self.out / "pending.json"
        if pending_path.exists():
            self.pending = json.loads(pending_path.read_text(encoding="utf-8"))
        buckets_path = self.out / "buckets.json"
        if buckets_path.exists():
            for name, values in json.loads(buckets_path.read_text(encoding="utf-8")).items():
                if name in self.buckets:
                    self.buckets[name] = set(values)
        else:
            self._rebuild_buckets()
        ready_path = self.out / "ready.jsonl"
        if ready_path.exists():
            for line in ready_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.announced.add(json.loads(line)["hypothesis"])
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        self._open_trade_index(self.out / "trades" / f"{day}.jsonl")
        self._load_suppress(self.out / "signals" / f"{day}.jsonl")
        self._load_coverage()
        for name, values in self.buckets.items():
            self.outcomes[name] = max(self.outcomes[name], len(values))

    def _rebuild_buckets(self) -> None:
        folder = self.out / "outcomes"
        if not folder.exists():
            return
        for path in folder.glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("gap") or item.get("hypothesis") not in self.buckets:
                    continue
                second = item.get("signal_second")
                if second is not None:
                    self.buckets[item["hypothesis"]].add(int(second) // BUCKET_SECONDS)

    def _open_trade_index(self, path: Path) -> None:
        """Load every stored trade id. Decode the tail as UTF-8."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._index is not None and self._id_day != path.stem:
            self._index.commit()
            self._index.close()
            self._index = None
        if self._index is None:
            self._index = TradeIndex(path.parent, path.stem)
            self._id_day = path.stem
        offset_path = path.with_name(path.stem + ".off")
        offset = 0
        if offset_path.exists():
            try:
                offset = int(offset_path.read_text(encoding="utf-8").strip() or "0")
            except ValueError:
                offset = 0
        if not path.exists():
            return
        report = recover_tail(path)
        if report["torn"]:
            print(
                f"saved torn tail {report['bytes']} bytes sha256 {report['sha256']} -> {report['saved']}",
                flush=True,
            )
        size = path.stat().st_size
        if offset > size or offset < 0:
            offset = 0

        def on_line(kind, item, detail, start, raw):
            if kind == "record" and item is not None:
                trade_id = item.get("id")
                if trade_id:
                    self._index.remember_existing(str(trade_id))
                return
            if kind in ("invalid", "undecodable"):
                self._quarantine(path, kind, start, raw, detail)

        classified = scan_jsonl(path, offset, on_line)
        self._index.commit()
        offset_path.write_text(str(classified), encoding="utf-8")
        if not self._gap:
            return
        last_ms = report.get("last_received_ms")
        if not isinstance(last_ms, int):
            last_ms = self.last_closed * 1000
        self.last_closed = max(self.last_closed, last_ms // 1000)
        note_collection_gap(
            self.out / "uncovered.json",
            last_ms,
            TORN_REASON if report["torn"] else GAP_REASON,
        )
        self._resumed = False

    def _trade_seen(self, trade_id: str) -> bool:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        if self._index is None or self._id_day != day:
            self._open_trade_index(self.out / "trades" / f"{day}.jsonl")
        assert self._index is not None
        return self._index.seen(trade_id)

    def _id_path(self) -> Path:
        day = self._id_day or datetime.now(UTC).strftime("%Y-%m-%d")
        return self.out / "trades" / f"{day}.ids"

    def _note_trade_offset(self) -> None:
        if not self._id_day:
            return
        path = self.out / "trades" / f"{self._id_day}.jsonl"
        if path.exists():
            path.with_name(self._id_day + ".off").write_text(str(path.stat().st_size), encoding="utf-8")

    def _quarantine(self, path: Path, kind: str, start: int, raw: bytes, detail: str) -> None:
        self.quarantined += 1
        append_quarantine(path, kind, start, raw, detail)
        print(f"quarantine {path.name} {kind} offset {start} {detail}", flush=True)

    def _note_resume(self, received: float) -> None:
        if self._resumed:
            return
        self._resumed = True
        note_resume(self.out / "uncovered.json", int(received * 1000))

    def _load_suppress(self, path: Path) -> None:
        if not path.exists():
            return

        def on_line(kind, item, detail, start, raw):
            if kind in ("invalid", "undecodable"):
                self._quarantine(path, kind, start, raw, detail)
                return
            if kind != "record" or item is None:
                return
            state = self.states.get(item.get("symbol"))
            if state is None:
                return
            name = item.get("hypothesis")
            due = item.get("due_second")
            if not name or due is None:
                return
            state.suppress[name] = max(state.suppress.get(name, 0), int(due))

        scan_jsonl(path, 0, on_line)

    def _load_coverage(self) -> None:
        """Keep the hours already stored. A restart must not replace them."""
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        path = self.out / "quality" / f"hourly-{day}-{PERIOD}.json"
        if not path.exists():
            self._coverage_loaded = True
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as error:
            print(f"quality file not loaded {error!r}", flush=True)
            return
        if payload.get("period") != PERIOD:
            print("quality file left untouched: different period", flush=True)
            return
        names = (
            "seconds", "fresh", "trade", "liq", "depth",
            "liq_fresh", "trade_fresh", "spike", "spike_fresh",
            "jump", "jump_fresh",
        )
        for symbol, hours in (payload.get("hourly") or {}).items():
            dest = self.hourly.setdefault(symbol, {})
            for key, counts in hours.items():
                dest[int(key)] = {name: int(counts.get(name) or 0) for name in names}
        for symbol, groups in (payload.get("volatility") or {}).items():
            dest = self.volatility.setdefault(symbol, {})
            for name, counts in groups.items():
                dest[name] = {
                    "seconds": int(counts.get("seconds") or 0),
                    "fresh": int(counts.get("fresh") or 0),
                }
        self._coverage_loaded = True

    def _append(self, kind: str, row: dict) -> None:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        path = self.out / kind / f"{day}.jsonl"
        self._writer.put(path, json.dumps(row, separators=(",", ":")) + "\n")

    def _append_raw(self, name: str, row: dict) -> None:
        self._writer.put(self.out / name, json.dumps(row, separators=(",", ":")) + "\n")

    def drain(self) -> None:
        if self._index is not None:
            self._index.commit()
        self._writer.drain()

    def note_lag(self, name: str, arrived: float, message: dict, queue_ms: float, process_ms: float) -> None:
        gateway = _num(message.get("ts"))
        match = _num(message.get("cts"))
        if match is None:
            data = message.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict):
                match = _num(data[0].get("T"))
        arrived_ms = int(arrived * 1000)
        if gateway is not None:
            self.gateway_ms.append(arrived_ms - int(gateway))
            self.lags.append(arrived_ms - int(gateway))
        if match is not None:
            self.match_ms.append(arrived_ms - int(match))
        self.queue_ms.append(int(queue_ms))
        self.process_ms.append(int(process_ms))
        self.messages[name] = self.messages.get(name, 0) + 1

    def _note_cover(self, symbol: str, second: int, cover: dict) -> None:
        hour = second // 3600
        cell = self.hourly.setdefault(symbol, {}).setdefault(hour, {
            "seconds": 0, "fresh": 0, "trade": 0, "liq": 0, "depth": 0,
            "liq_fresh": 0, "trade_fresh": 0, "spike": 0, "spike_fresh": 0,
            "jump": 0, "jump_fresh": 0,
        })
        cell["seconds"] += 1
        fresh = bool(cover.get("fresh"))
        if fresh:
            cell["fresh"] += 1
        if cover.get("trade"):
            cell["trade"] += 1
            if fresh:
                cell["trade_fresh"] += 1
        if cover.get("liq"):
            cell["liq"] += 1
            if fresh:
                cell["liq_fresh"] += 1
        if cover.get("spike"):
            cell["spike"] += 1
            if fresh:
                cell["spike_fresh"] += 1
        if cover.get("depth"):
            cell["depth"] += 1
        move = cover.get("move")
        if move is not None and move >= 0.0005:
            cell["jump"] += 1
            if fresh:
                cell["jump_fresh"] += 1
        groups = self.volatility.get(symbol)
        if groups is None or move is None:
            return
        for name, edge in VOL_BINS:
            if move < edge:
                groups[name]["seconds"] += 1
                if cover.get("fresh"):
                    groups[name]["fresh"] += 1
                break

    def _write_coverage(self) -> None:
        if not self._coverage_loaded:
            print("quality file left untouched", flush=True)
            return
        folder = self.out / "quality"
        folder.mkdir(parents=True, exist_ok=True)
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        payload = {
            "period": PERIOD,
            "hourly": {symbol: {str(hour): counts for hour, counts in hours.items()}
                       for symbol, hours in self.hourly.items()},
            "volatility": self.volatility,
        }
        (folder / f"hourly-{day}-{PERIOD}.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def _mark_period(self) -> None:
        path = self.out / "quality_periods.jsonl"
        if path.exists():
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                try:
                    if json.loads(lines[-1]).get("version") == PERIOD:
                        return
                except json.JSONDecodeError:
                    pass
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "version": PERIOD,
                "started": int(time.time()),
                "hypothesis_clock": self.started,
                "freshness_ms": 3000,
                "note": "same orderbook.1 update id refreshes the quote and is not a trade duplicate; this period is not merged with earlier ones",
            }) + "\n")


def _topics() -> tuple[list[str], list[str], list[str]]:
    market = []
    bbo = []
    for symbol in UNIVERSE:
        market.append(f"publicTrade.{symbol}")
        market.append(f"allLiquidation.{symbol}")
        market.append(f"tickers.{symbol}")
        bbo.append(f"orderbook.1.{symbol}")
    depth = [f"orderbook.50.{symbol}" for symbol in DEPTH_SYMBOLS]
    return market, bbo, depth


async def _listen(name: str, topics: list[str], recorder: Recorder, method: str) -> None:
    incoming: asyncio.Queue = asyncio.Queue()
    await asyncio.gather(
        _socket(name, topics, recorder, incoming),
        _consume(name, recorder, method, incoming),
    )


async def _socket(name: str, topics: list[str], recorder: Recorder, incoming: asyncio.Queue) -> None:
    import websockets

    while True:
        try:
            async with websockets.connect(URL, ping_interval=20, max_size=8_000_000) as ws:
                for offset in range(0, len(topics), 40):
                    await ws.send(json.dumps({"op": "subscribe", "args": topics[offset:offset + 40]}))
                print(f"{datetime.now(UTC).isoformat()} {name} subscribed {len(topics)}", flush=True)
                async for raw in ws:
                    arrived = time.time()
                    recorder.last_rx[name] = arrived
                    recorder.stall_open[name] = False
                    message = json.loads(raw)
                    # Level-1 quotes are stored before the queue, so a busy
                    # consumer cannot close their second as empty.
                    if name == "bbo" and isinstance(message, dict) and message.get("op") not in ("subscribe", "ping", "pong"):
                        recorder.book(message, arrived)
                    await incoming.put((arrived, message))
                    recorder.queue_hwm[name] = max(recorder.queue_hwm.get(name, 0), incoming.qsize())
        except Exception as error:
            recorder.reconnects[name] += 1
            print(f"{datetime.now(UTC).isoformat()} reconnect {name} {error!r}", flush=True)
            await asyncio.sleep(5)


async def _consume(name: str, recorder: Recorder, method: str, incoming: asyncio.Queue) -> None:
    while True:
        arrived, message = await incoming.get()
        started = time.time()
        if not isinstance(message, dict):
            message = json.loads(message)
        if message.get("op") in ("subscribe", "ping", "pong"):
            if message.get("success") is False:
                print(message, flush=True)
            continue
        mark = time.perf_counter()
        if name != "bbo":
            getattr(recorder, method)(message, arrived)
        recorder.note_lag(name, arrived, message, (started - arrived) * 1000, (time.perf_counter() - mark) * 1000)


async def _clock(recorder: Recorder) -> None:
    while True:
        await asyncio.sleep(0.25)
        now = int(time.time())
        wall = time.time()
        for name in ("market", "bbo", "depth"):
            if wall - recorder.last_rx[name] > 30 and not recorder.stall_open[name]:
                recorder.stalls[name] += 1
                recorder.stall_open[name] = True
        expire_through, flush_through = seconds_to_close(recorder.last_closed, now)
        if expire_through > recorder.last_closed:
            recorder.expire(recorder.last_closed + 1, expire_through)
            recorder.last_closed = expire_through
        while recorder.last_closed < flush_through:
            recorder.last_closed += 1
            # A catch-up of many seconds must not hold the sockets shut.
            recorder.flush(recorder.last_closed, persist=False)
            await asyncio.sleep(0)
        if recorder.last_closed > expire_through or flush_through > expire_through:
            recorder._persist()
        if wall - recorder.last_status_at >= 60:
            recorder.last_status_at = wall
            recorder.write_status()


async def run(out: Path) -> None:
    recorder = Recorder(out)
    recorder.sync_io = False
    threading.Thread(target=recorder._commit_loop, name="forward-index", daemon=True).start()
    recorder._mark_period()
    print(f"{datetime.now(UTC).isoformat()} id index ready period {PERIOD}", flush=True)
    market, bbo, depth = _topics()
    await asyncio.gather(
        _listen("market", market, recorder, "market"),
        _listen("bbo", bbo, recorder, "book"),
        _listen("depth", depth, recorder, "book"),
        _clock(recorder),
    )


def _current_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forward public-data recorder. No orders.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    asyncio.run(run(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
