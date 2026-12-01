"""Paper observation of research candidates on live public Bybit data.

No keys, no orders: every hour it reads public candles, books paper trades and
writes them to disk. Strategies:
  vah      1h VAH-rejection long, 24 hours (docs/paper-vah-protocol.md)
  squeeze  4h squeeze break-down short, 4 bars (docs/futures-iteration-12-protocol.md, part 7)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from research.bybit_history import _exchange, funding, instruments, klines
from research.signal_scan import indicator_signals, value_area

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
CAPITAL = 1000.0
SLOT = 0.05
MAX_OPEN = 20
HOLD_HOURS = 24
FEE = 0.00055
TOP = 40
MIN_AGE_DAYS = 180
MIN_TURNOVER = 5e6
PROFILE_HOURS = 720
BINS = 50
STOP_DRAWDOWN = 0.20


def levels_before(hourly: pd.DataFrame, day_start: pd.Timestamp) -> tuple[float, float, float] | None:
    window = hourly[hourly["date"] < day_start].tail(PROFILE_HOURS)
    if len(window) < PROFILE_HOURS or window["volume"].sum() <= 0:
        return None
    lo, hi = window["low"].min(), window["high"].max()
    if not hi > lo:
        return None
    edges = np.linspace(lo, hi, BINS + 1)
    typical = (window["high"] + window["low"] + window["close"]) / 3
    hist, _ = np.histogram(typical, bins=edges, weights=window["volume"])
    poc, a, b = value_area(hist)
    return float((edges[poc] + edges[poc + 1]) / 2), float(edges[b + 1]), float(edges[a])


def rejected_vah(hourly: pd.DataFrame, vah: float) -> bool:
    last, prev = hourly.iloc[-1], hourly.iloc[-2]
    return bool(last["high"] > vah and last["close"] < vah and prev["close"] < vah)


def month_universe(exchange, month_start: pd.Timestamp) -> list[str]:
    start_ms = int((month_start - pd.Timedelta(days=30)).timestamp() * 1000)
    end_ms = int(month_start.timestamp() * 1000) - DAY_MS
    ranked = []
    for item in instruments(exchange):
        if item["status"] != "Trading":
            continue
        if (month_start.timestamp() * 1000 - item["launch_ms"]) / DAY_MS < MIN_AGE_DAYS:
            continue
        daily = klines(exchange, item["symbol"], "D", start_ms, end_ms, DAY_MS)
        if len(daily) < 30:
            continue
        average = float(daily["turnover"].mean())
        if average >= MIN_TURNOVER:
            ranked.append((average, item["symbol"]))
    ranked.sort(reverse=True)
    return [symbol for _, symbol in ranked[:TOP]]


@dataclass(frozen=True)
class Strategy:
    interval: str
    bar_hours: int
    history_bars: int
    hold_bars: int
    direction: int
    signal: Callable[[pd.DataFrame, dict, str, pd.Timestamp], float | None]


def vah_signal(closed: pd.DataFrame, state: dict, symbol: str, hour: pd.Timestamp) -> float | None:
    cache = state["levels"]["vah"]
    if symbol not in cache:
        levels = levels_before(closed, hour.floor("D"))
        cache[symbol] = levels[1] if levels else None
    vah = cache[symbol]
    return vah if vah is not None and rejected_vah(closed.tail(2), vah) else None


def squeeze_signal(closed: pd.DataFrame, state: dict, symbol: str, hour: pd.Timestamp) -> float | None:
    frame = closed.reset_index(drop=True)
    fired = indicator_signals(frame)["squeeze_break_down"].fillna(False)
    return float(frame["close"].iloc[-1]) if bool(fired.iloc[-1]) else None


STRATEGIES = {
    "vah": Strategy("60", 1, PROFILE_HOURS + 48, HOLD_HOURS, 1, vah_signal),
    "squeeze": Strategy("240", 4, 300, 4, -1, squeeze_signal),
}


class Book:
    def __init__(self, folder: Path):
        self.folder = folder
        self.state_path = folder / "state.json"
        self.trades_path = folder / "trades.csv"
        folder.mkdir(parents=True, exist_ok=True)
        default = {"started": None, "equity": CAPITAL, "peak": CAPITAL, "open": [], "universe": {},
                   "levels": {}, "last_hour": None, "stopped": None}
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else default

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")

    def record(self, trade: dict) -> None:
        key = (str(trade.get("symbol")), str(trade.get("entry_time")), str(trade.get("exit_price")))
        if not hasattr(self, "_seen"):
            self._seen: set[tuple[str, str, str]] = set()
            if self.trades_path.exists():
                with self.trades_path.open(encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        self._seen.add((row.get("symbol", ""), row.get("entry_time", ""), row.get("exit_price", "")))
        if key in self._seen:
            return
        self._seen.add(key)
        new = not self.trades_path.exists()
        with self.trades_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trade))
            if new:
                writer.writeheader()
            writer.writerow(trade)


def hours_due(last: str | None, now: datetime, bar_hours: int) -> list[pd.Timestamp]:
    """Bar opens still to observe, oldest first. The bar in `last` is not repeated."""
    end = pd.Timestamp(now).floor("h")
    if last is None:
        return [end]
    start = pd.Timestamp(last) + pd.Timedelta(hours=bar_hours)
    if start > end:
        return []
    return [hour for hour in pd.date_range(start, end, freq="h") if hour.hour % bar_hours == 0]


def step(exchange, book: Book, now: datetime, strategy: Strategy = STRATEGIES["vah"]) -> None:
    state = book.state
    hour = pd.Timestamp(now).floor("h")
    if state["last_hour"] == str(hour) or state["stopped"] or hour.hour % strategy.bar_hours:
        return
    state["started"] = state["started"] or str(hour)
    month = hour.strftime("%Y-%m")
    if month not in state["universe"]:
        state["universe"][month] = month_universe(exchange, pd.Timestamp(month + "-01", tz="UTC"))
        print(f"{hour} universe {month}: {len(state['universe'][month])} symbols", flush=True)
    members = state["universe"][month]
    day = str(hour.floor("D"))
    if state["levels"].get("day") != day:
        state["levels"] = {"day": day, "vah": {}}
    hour_ms = int(hour.timestamp() * 1000)
    bar_ms = strategy.bar_hours * HOUR_MS
    candles = {}
    for symbol in set(members) | {t["symbol"] for t in state["open"]}:
        frame = klines(exchange, symbol, strategy.interval, hour_ms - strategy.history_bars * bar_ms, hour_ms, bar_ms)
        candles[symbol] = frame
    still_open = []
    for trade in state["open"]:
        frame = candles[trade["symbol"]]
        exit_time = pd.Timestamp(trade["exit_due"])
        row = frame[frame["date"] == exit_time]
        if exit_time > hour or row.empty:
            still_open.append(trade)
            continue
        exit_price = float(row["open"].iloc[0])
        rates = funding(exchange, trade["symbol"], int(pd.Timestamp(trade["entry_time"]).timestamp() * 1000) + 1,
                        int(exit_time.timestamp() * 1000))
        paid = float(rates["funding_rate"].sum()) if len(rates) else 0.0
        side = trade.get("direction", 1)
        net = side * (exit_price / trade["entry_price"] - 1) - side * paid - 2 * FEE
        pnl = trade["notional"] * net
        state["equity"] += pnl
        state["peak"] = max(state["peak"], state["equity"])
        book.record({**trade, "exit_price": exit_price, "funding": paid, "net": net, "pnl": pnl,
                     "equity": state["equity"]})
        print(f"{hour} exit {trade['symbol']} net={net:+.4%} equity={state['equity']:.2f}", flush=True)
    state["open"] = still_open
    if state["equity"] < state["peak"] - STOP_DRAWDOWN * CAPITAL:
        state["stopped"] = f"{hour}: drawdown limit"
    held = {t["symbol"] for t in state["open"]}
    for symbol in members:
        if state["stopped"] or len(state["open"]) >= MAX_OPEN or symbol in held:
            continue
        frame = candles[symbol]
        closed = frame[frame["date"] < hour]
        current = frame[frame["date"] == hour]
        if len(closed) < strategy.history_bars - 48 // strategy.bar_hours or current.empty:
            continue
        level = strategy.signal(closed, state, symbol, hour)
        if level is None:
            continue
        entry = float(current["open"].iloc[0])
        state["open"].append({"symbol": symbol, "entry_time": str(hour), "entry_price": entry, "vah": level,
                              "direction": strategy.direction, "notional": SLOT * CAPITAL,
                              "exit_due": str(hour + pd.Timedelta(hours=strategy.hold_bars * strategy.bar_hours))})
        held.add(symbol)
        print(f"{hour} entry {symbol} side={strategy.direction:+d} price={entry} level={level:.6g}", flush=True)
    state["last_hour"] = str(hour)
    book.save()


def status(book: Book) -> None:
    state = book.state
    closed = pd.read_csv(book.trades_path) if book.trades_path.exists() else pd.DataFrame()
    summary = {
        "started": state["started"], "last_hour": state["last_hour"], "stopped": state["stopped"],
        "equity": round(state["equity"], 2), "return": round(state["equity"] / CAPITAL - 1, 4),
        "open_trades": len(state["open"]), "closed_trades": int(len(closed)),
        "avg_net": float(closed["net"].mean()) if len(closed) else None,
        "win_rate": float((closed["net"] > 0).mean()) if len(closed) else None,
        "max_drawdown_vs_capital": round((state["equity"] - state["peak"]) / CAPITAL, 4),
    }
    print(json.dumps(summary, indent=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paper observation, no orders.")
    parser.add_argument("command", choices=("run", "once", "status"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategy", choices=tuple(STRATEGIES), default="vah")
    args = parser.parse_args(argv)
    book = Book(args.out)
    if args.command == "status":
        status(book)
        return 0
    exchange = _exchange()
    strategy = STRATEGIES[args.strategy]
    while True:
        now = datetime.now(UTC)
        for hour in hours_due(book.state["last_hour"], now, strategy.bar_hours):
            try:
                step(exchange, book, hour.to_pydatetime(), strategy)
            except Exception as error:  # keep observing through transient API errors
                print(f"{datetime.now(UTC).isoformat()} error: {error!r}", flush=True)
                break
        if args.command == "once":
            return 0
        now = datetime.now(UTC)
        wake = (now + timedelta(hours=1)).replace(minute=1, second=0, microsecond=0)
        time.sleep(max(30.0, (wake - now).total_seconds()))


if __name__ == "__main__":
    raise SystemExit(main())
