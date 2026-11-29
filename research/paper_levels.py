"""Paper observation of the level rules from iteration 15. No keys, no orders.

Pre-registered in docs/futures-iteration-15-protocol.md: the 1h configuration of
each strategy with the best discovery t-statistic. 4h_break_3R is extra and
exploratory: it was positive in every window but missed the t >= 2 bar, so it
is not a candidate. Risk is 1% of paper equity, total notional at most 10x.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from research.bybit_history import _exchange, funding, klines
from research.intraday import atr
from research.levels import MAX_BARS, MAX_LEVERAGE, RISK, find_levels, level_events
from research.paper_vah import CAPITAL, FEE, Book, month_universe

HISTORY_DAYS = 75
# Discovery window of the backtest, used as the baseline a live day is compared with.
BASELINE = {
    "1h_break_3R": {"role": "pre-registered", "avg_r": -0.044, "positive_days": 0.36, "positive_weeks": 0.33},
    "1h_retest_3R": {"role": "pre-registered", "avg_r": -0.083, "positive_days": 0.36, "positive_weeks": 0.29},
    "1h_reject_3R": {"role": "pre-registered", "avg_r": -0.174, "positive_days": 0.37, "positive_weeks": 0.19},
    "4h_break_3R": {"role": "exploratory, failed the t >= 2 rule", "avg_r": 0.085, "positive_days": 0.39,
                    "positive_weeks": 0.48},
}
RULES = {
    "1h_break_3R": ("break", 3, 1, "60"),
    "1h_retest_3R": ("retest", 3, 1, "60"),
    "1h_reject_3R": ("reject", 3, 1, "60"),
    "4h_break_3R": ("break", 3, 4, "240"),
}


def fits(equity: float, open_notional: float, new_notional: float) -> bool:
    return equity > 0 and open_notional + new_notional <= MAX_LEVERAGE * equity


def signal_now(closed: pd.DataFrame, strategy: str) -> tuple[float, float] | None:
    """Direction and stop if this strategy fires on the last closed bar."""
    if len(closed) < 48:
        return None
    frame = closed.reset_index(drop=True)
    hits = [item for item in level_events(frame, find_levels(frame), atr(frame))[strategy]
            if item[0] == len(frame) - 1]
    if not hits:
        return None
    _, direction, stop = sorted(hits)[0]
    return float(direction), float(stop)


def resolve_trade(complete: pd.DataFrame, entry_time: pd.Timestamp, direction: float, stop: float,
                  target: float, max_bars: int, bar: pd.Timedelta,
                  current: tuple[pd.Timestamp, float] | None = None) -> tuple[pd.Timestamp, float] | None:
    """Stop, target or time exit. A bar touching both counts as the stop.

    `complete` holds only finished bars. The time exit is the open of the bar
    `max_bars` after entry, passed in `current` when that bar is just opening.
    Returns None while the trade is still open. Same prices as bracket_trades.
    """
    if complete.empty:
        return None
    dates = pd.DatetimeIndex(complete["date"])
    entry_at = int(dates.get_indexer([entry_time])[0])
    if entry_at < 0:
        return None
    opens, highs, lows = (complete[c].to_numpy(float) for c in ("open", "high", "low"))
    deadline = entry_at + max_bars
    for k in range(entry_at, min(deadline, len(complete))):
        stop_hit = lows[k] <= stop if direction > 0 else highs[k] >= stop
        target_hit = highs[k] >= target if direction > 0 else lows[k] <= target
        if stop_hit:
            price = min(stop, opens[k]) if direction > 0 else max(stop, opens[k])
            return dates[k] + bar, float(price)
        if target_hit:
            return dates[k] + bar, float(target)
    if deadline < len(complete):
        return dates[deadline], float(opens[deadline])
    if current is not None and deadline == len(complete) and current[0] == dates[entry_at] + max_bars * bar:
        return current
    return None


def _close(exchange, book: Book, trade: dict, exit_time: pd.Timestamp, price: float) -> None:
    state = book.state
    rates = funding(exchange, trade["symbol"], int(pd.Timestamp(trade["entry_time"]).timestamp() * 1000) + 1,
                    int(exit_time.timestamp() * 1000))
    paid = float(rates["funding_rate"].sum()) if len(rates) else 0.0
    side = trade["direction"]
    net = side * (price / trade["entry_price"] - 1) - side * paid - 2 * FEE
    pnl = trade["notional"] * net
    state["equity"] += pnl
    state["peak"] = max(state["peak"], state["equity"])
    book.record({**trade, "exit_time": str(exit_time), "exit_price": price, "funding": paid,
                 "net": net, "r": net / trade["risk"], "pnl": pnl, "equity": state["equity"]})
    print(f"exit {trade['symbol']} {trade['strategy']} net={net:+.4%} R={net / trade['risk']:+.2f} "
          f"equity={state['equity']:.2f}", flush=True)


def hours_due(books: dict[str, Book], now: datetime) -> list[pd.Timestamp]:
    """Every hour from the oldest missed bar to now. `step` ignores a book that is already current."""
    end = pd.Timestamp(now).floor("h")
    starts = []
    for name, book in books.items():
        last = book.state["last_hour"]
        starts.append(end if last is None else pd.Timestamp(last) + pd.Timedelta(hours=RULES[name][2]))
    start = min(starts)
    if start > end:
        return []
    return list(pd.date_range(start, end, freq="h"))


def step(exchange, books: dict[str, Book], now: datetime) -> None:
    hour = pd.Timestamp(now).floor("h")
    pending = {name: book for name, book in books.items()
               if not book.state["stopped"] and book.state["last_hour"] != str(hour.floor(f"{RULES[name][2]}h"))}
    if not pending:
        return
    month = hour.strftime("%Y-%m")
    members = next((book.state["universe"][month] for book in books.values() if month in book.state["universe"]), None)
    if members is None:
        saved = Path("user_data/research/paper/vah/state.json")
        if saved.exists():
            members = json.loads(saved.read_text(encoding="utf-8")).get("universe", {}).get(month)
        if members is None:
            members = month_universe(exchange, pd.Timestamp(month + "-01", tz="UTC"))
        print(f"{hour} universe {month}: {len(members)} symbols", flush=True)
    needed = {trade["symbol"] for book in pending.values() for trade in book.state["open"]} | set(members)
    hour_ms = int(hour.timestamp() * 1000)
    frames: dict[tuple[str, int], pd.DataFrame] = {}
    for bar_hours, interval in sorted({(RULES[name][2], RULES[name][3]) for name in pending}):
        bar_open = hour.floor(f"{bar_hours}h")
        if any(book.state["last_hour"] != str(bar_open) for name, book in pending.items() if RULES[name][2] == bar_hours):
            for symbol in needed:
                frames[(symbol, bar_hours)] = klines(
                    exchange, symbol, interval, hour_ms - HISTORY_DAYS * 86_400_000, hour_ms, bar_hours * 3_600_000)
    for name, book in pending.items():
        strategy, reward, bar_hours, _ = RULES[name]
        bar_open = hour.floor(f"{bar_hours}h")
        if book.state["last_hour"] == str(bar_open):
            continue
        state = book.state
        state["started"] = state["started"] or str(bar_open)
        state["universe"][month] = members
        bar = pd.Timedelta(hours=bar_hours)
        still = []
        for trade in state["open"]:
            frame = frames.get((trade["symbol"], bar_hours), pd.DataFrame())
            complete = frame[frame["date"] < bar_open] if len(frame) else frame
            current_row = frame[frame["date"] == bar_open] if len(frame) else frame
            current = (bar_open, float(current_row["open"].iloc[0])) if len(current_row) else None
            outcome = resolve_trade(complete.reset_index(drop=True), pd.Timestamp(trade["entry_time"]),
                                    trade["direction"], trade["stop"], trade["target"], MAX_BARS, bar, current)
            if outcome is None or outcome[0] > bar_open:
                still.append(trade)
            else:
                _close(exchange, book, trade, *outcome)
        state["open"] = still
        if hour == bar_open:
            held = {trade["symbol"] for trade in state["open"]}
            used = sum(trade["notional"] for trade in state["open"])
            for symbol in members:
                if symbol in held:
                    continue
                frame = frames.get((symbol, bar_hours), pd.DataFrame())
                closed = frame[frame["date"] < hour]
                current = frame[frame["date"] == hour]
                if current.empty:
                    continue
                fired = signal_now(closed, strategy)
                if fired is None:
                    continue
                direction, stop = fired
                entry = float(current["open"].iloc[0])
                distance = (entry - stop) * direction
                if distance <= 0:
                    continue
                risk = distance / entry
                notional = RISK * state["equity"] / risk
                if not fits(state["equity"], used, notional):
                    print(f"{hour} skip {symbol} {name}: notional above {MAX_LEVERAGE:.0f}x", flush=True)
                    continue
                target = entry + direction * reward * distance
                state["open"].append({"symbol": symbol, "strategy": name, "entry_time": str(hour),
                                      "entry_price": entry, "direction": direction, "stop": stop,
                                      "target": target, "risk": risk, "notional": notional})
                used += notional
                held.add(symbol)
                print(f"{hour} entry {symbol} {name} side={direction:+.0f} price={entry} "
                      f"stop={stop:.6g} notional={notional:.0f}", flush=True)
        state["last_hour"] = str(bar_open)
        book.save()


def _period_pnl(closed: pd.DataFrame, start: pd.Timestamp) -> float:
    if closed.empty:
        return 0.0
    exits = pd.to_datetime(closed["exit_time"], utc=True)
    return float(closed.loc[exits >= start, "pnl"].sum())


def status(books: dict[str, Book]) -> None:
    now = pd.Timestamp.now(tz="UTC")
    dubai = now.tz_convert("Asia/Dubai")
    out = {"as_of_dubai": str(dubai), "strategies": {}}
    for name, book in books.items():
        state = book.state
        closed = pd.read_csv(book.trades_path) if book.trades_path.exists() else pd.DataFrame()
        baseline = BASELINE[name]
        out["strategies"][name] = {
            "role": baseline["role"],
            "last_bar": state["last_hour"],
            "equity": round(state["equity"], 2),
            "return": round(state["equity"] / CAPITAL - 1, 4),
            "open_trades": len(state["open"]),
            "closed_trades": int(len(closed)),
            "avg_r": float(closed["r"].mean()) if len(closed) else None,
            "today_pnl_utc": round(_period_pnl(closed, now.floor("D")), 2),
            "week_pnl_utc": round(_period_pnl(closed, now.floor("D") - pd.Timedelta(days=now.dayofweek)), 2),
            "backtest_avg_r": baseline["avg_r"],
            "backtest_green_days": baseline["positive_days"],
            "backtest_green_weeks": baseline["positive_weeks"],
        }
    print(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> int:
    import time

    parser = argparse.ArgumentParser(description="Paper level trades, no orders.")
    parser.add_argument("command", choices=("run", "once", "status"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategy", default="levels")
    args = parser.parse_args(argv)
    names = list(RULES) if args.strategy == "levels" else [args.strategy]
    books = {name: Book(args.out / name) for name in names}
    if args.command == "status":
        status(books)
        return 0
    exchange = _exchange()
    while True:
        now = datetime.now(UTC)
        for hour in hours_due(books, now):
            try:
                step(exchange, books, hour.to_pydatetime())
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
