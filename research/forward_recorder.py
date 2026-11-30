"""Public Bybit collector for the iteration-23 forward study.

Two sockets. One carries trades, liquidations and tickers for forty symbols.
The other carries the level-1 book for those forty and the level-50 book for
the original ten. Raw 10ms and 20ms messages are not stored. One state row per
symbol is written each receipt-second. No keys and no orders.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from research.forward_rules import (
    DEPTH_SYMBOLS,
    UNIVERSE,
    SymbolState,
    apply_levels,
    depth_notionals,
    note_prices,
    ready,
)

URL = "wss://stream.bybit.com/v5/public/linear"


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
        self.books = {symbol: {"bids": {}, "asks": {}, "ready": False, "last": 0.0, "resets": 0} for symbol in DEPTH_SYMBOLS}
        self.pending: list[dict] = []
        self.started = int(time.time())
        self.last_closed = self.started - 1
        self.ids: set[str] = set()
        self.id_order: deque[str] = deque()
        self.lags: deque[int] = deque(maxlen=2000)
        self.reconnects = {"market": 0, "book": 0}
        self.messages = {"market": 0, "book": 0}
        self.duplicates = 0
        self.gaps = 0
        self.last_trade: dict[str, int] = {}
        self.outcomes: dict[str, int] = {name: 0 for name in (
            "liquidation_cascade", "liquidation_exhaustion", "book_imbalance", "microprice_deviation",
            "spread_recovery", "liquidity_recovery", "large_trade_impact", "oi_liquidation")}
        self.signals = dict(self.outcomes)
        self.announced: set[str] = set()
        self.last_status = -1
        self.out.mkdir(parents=True, exist_ok=True)

    def market(self, message: dict, received: float) -> None:
        self.messages["market"] += 1
        topic = str(message.get("topic") or "")
        if topic.startswith("publicTrade.") or topic.startswith("allLiquidation."):
            self._prints(message, received, liquidation=topic.startswith("allLiquidation."))
        elif topic.startswith("tickers."):
            self._ticker(message, received)

    def book(self, message: dict, received: float) -> None:
        self.messages["book"] += 1
        topic = str(message.get("topic") or "")
        parts = topic.split(".")
        if len(parts) != 3 or parts[0] != "orderbook":
            return
        level, symbol = parts[1], parts[2]
        data = _data(message)
        stamp = _num(message.get("ts"))
        if stamp is not None:
            self.lags.append(int(received * 1000) - int(stamp))
        if level == "1" and symbol in self.states:
            bids = data.get("b") or []
            asks = data.get("a") or []
            if bids and asks:
                self.states[symbol].on_bbo(float(bids[0][0]), float(asks[0][0]), float(bids[0][1]), float(asks[0][1]))
            return
        if level != "50" or symbol not in self.books:
            return
        stored = self.books[symbol]
        snapshot = message.get("type") == "snapshot" or data.get("u") == 1
        if snapshot and stored["ready"]:
            stored["resets"] += 1
        stored["bids"] = apply_levels(stored["bids"], data.get("b") or [], snapshot)
        stored["asks"] = apply_levels(stored["asks"], data.get("a") or [], snapshot)
        stored["ready"] = True
        stored["last"] = received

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
            if stamp is not None:
                self.lags.append(int(received * 1000) - int(stamp))
            if liquidation:
                state.on_liquidation(str(side), notional)
                continue
            trade_id = item.get("i")
            if trade_id:
                if trade_id in self.ids:
                    self.duplicates += 1
                    continue
                self.ids.add(trade_id)
                self.id_order.append(trade_id)
                if len(self.id_order) > 200_000:
                    self.ids.discard(self.id_order.popleft())
            if stamp is not None:
                previous = self.last_trade.get(symbol)
                current = int(stamp)
                if previous is not None and (current < previous or current - previous > 300_000):
                    self.gaps += 1
                self.last_trade[symbol] = current
            state.on_trade(str(side), notional)
            self._append("trades", {"s": symbol, "side": side, "notional": notional, "t": stamp,
                                    "received": int(received * 1000), "id": trade_id})

    def _ticker(self, message: dict, received: float) -> None:
        data = _data(message)
        symbol = data.get("symbol")
        state = self.states.get(symbol)
        if state is None:
            return
        stamp = _num(message.get("ts"))
        if stamp is not None:
            self.lags.append(int(received * 1000) - int(stamp))
        bid = _num(data.get("bid1Price"))
        ask = _num(data.get("ask1Price"))
        # The level-1 book is the BBO used for signals. A ticker quote only fills a gap.
        if state.bbo is None and bid and ask:
            state.on_bbo(bid, ask, _num(data.get("bid1Size")) or 0.0, _num(data.get("ask1Size")) or 0.0)
        state.on_ticker(_num(data.get("markPrice")), _num(data.get("indexPrice")),
                        _num(data.get("openInterest")), _num(data.get("fundingRate")))

    def flush(self, second: int) -> None:
        now = time.time()
        rows = []
        new_signals = []
        for symbol, state in self.states.items():
            if symbol in self.books:
                stored = self.books[symbol]
                fresh = stored["ready"] and now - stored["last"] <= 5
                state.on_depth(depth_notionals(stored["bids"], stored["asks"]) if fresh else None)
            row, signals = state.close_second(second)
            rows.append(row)
            new_signals.extend(signals)
        path = self.out / "state" / f"{datetime.fromtimestamp(second, UTC):%Y-%m-%d}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "at", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
        by_symbol = {row["s"]: row for row in rows}
        done_all = []
        still = []
        # Prices are applied per symbol inside note_prices by filtering.
        for symbol, row in by_symbol.items():
            mine = [item for item in self.pending if item["symbol"] == symbol]
            others = [item for item in self.pending if item["symbol"] != symbol]
            book = {"bid10": row["bid10"], "ask10": row["ask10"]}
            done, rest = note_prices(mine, second, row["mid"], row["spread_bps"], book)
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

    def _outcome(self, item: dict, second: int) -> None:
        gap = bool(item.get("gap")) or item.get("out_mid") is None or item.get("ref_mid") is None
        if not gap:
            self.outcomes[item["hypothesis"]] += 1
        payload = {
            "hypothesis": item["hypothesis"], "symbol": item["symbol"],
            "signal_second": item["signal_second"], "direction": item["direction"],
            "ref_second": item["ref_second"], "due_second": item["due_second"],
            "ref_mid": item.get("ref_mid"), "out_mid": item.get("out_mid"),
            "ref_spread": item.get("ref_spread"), "out_spread": item.get("out_spread"),
            "ref_depth": item.get("ref_depth"), "out_depth": item.get("out_depth"),
            "gap": gap,
        }
        payload.update(item.get("extra") or {})
        self._append("outcomes", payload)
        if not gap and item["hypothesis"] not in self.announced and ready(self.started, second, self.outcomes[item["hypothesis"]]):
            self.announced.add(item["hypothesis"])
            self._append_raw("ready.jsonl", {"hypothesis": item["hypothesis"], "second": second,
                                             "outcomes": self.outcomes[item["hypothesis"]], "profitability": "not_evaluated"})

    def write_status(self) -> None:
        lags = sorted(self.lags)
        def pct(q: float) -> int | None:
            if not lags:
                return None
            return lags[min(len(lags) - 1, int(q * (len(lags) - 1)))]
        import os
        import resource
        status = {
            "started": self.started,
            "asof": int(time.time()),
            "reconnects": self.reconnects,
            "messages": self.messages,
            "duplicate_trade_ids": self.duplicates,
            "trade_gaps_or_reversals": self.gaps,
            "lag_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": lags[-1] if lags else None},
            "signals": self.signals,
            "outcomes": self.outcomes,
            "ready": sorted(self.announced),
            "coverage": {symbol: {"seconds": state.seconds, "fresh_bbo": state.fresh_bbo_seconds,
                                  "invalid_sides": state.invalid_sides}
                         for symbol, state in self.states.items()},
            "book_resets": {symbol: book["resets"] for symbol, book in self.books.items()},
            "mids": {symbol: None if state.bbo is None else (state.bbo[0] + state.bbo[1]) / 2
                     for symbol, state in self.states.items()},
            "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "pid": os.getpid(),
        }
        (self.out / "status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")

    def _append(self, kind: str, row: dict) -> None:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        folder = self.out / kind
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{day}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    def _append_raw(self, name: str, row: dict) -> None:
        with (self.out / name).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _topics() -> tuple[list[str], list[str]]:
    market = []
    book = []
    for symbol in UNIVERSE:
        market.append(f"publicTrade.{symbol}")
        market.append(f"allLiquidation.{symbol}")
        market.append(f"tickers.{symbol}")
        book.append(f"orderbook.1.{symbol}")
    for symbol in DEPTH_SYMBOLS:
        book.append(f"orderbook.50.{symbol}")
    return market, book


async def _listen(name: str, topics: list[str], recorder: Recorder, method: str) -> None:
    import websockets

    while True:
        try:
            async with websockets.connect(URL, ping_interval=20, max_size=8_000_000) as ws:
                for offset in range(0, len(topics), 40):
                    await ws.send(json.dumps({"op": "subscribe", "args": topics[offset:offset + 40]}))
                print(f"{datetime.now(UTC).isoformat()} {name} subscribed {len(topics)}", flush=True)
                async for raw in ws:
                    received = time.time()
                    message = json.loads(raw)
                    if message.get("op") in ("subscribe", "ping", "pong"):
                        if message.get("success") is False:
                            print(message, flush=True)
                        continue
                    getattr(recorder, method)(message, received)
        except Exception as error:
            recorder.reconnects[name] += 1
            print(f"{datetime.now(UTC).isoformat()} reconnect {name} {error!r}", flush=True)
            await asyncio.sleep(5)


async def _clock(recorder: Recorder) -> None:
    while True:
        await asyncio.sleep(0.25)
        now = int(time.time())
        while recorder.last_closed < now - 1:
            recorder.last_closed += 1
            recorder.flush(recorder.last_closed)
        if now % 60 == 0 and recorder.last_status != now // 60:
            recorder.last_status = now // 60
            recorder.write_status()


async def run(out: Path) -> None:
    recorder = Recorder(out)
    market, book = _topics()
    await asyncio.gather(
        _listen("market", market, recorder, "market"),
        _listen("book", book, recorder, "book"),
        _clock(recorder),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forward public-data recorder. No orders.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    asyncio.run(run(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
