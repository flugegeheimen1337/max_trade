"""Confirmed scan signals traded one at a time with fixed slots.

Entry at the next bar open, exit at the open `horizon` bars later, in the signal's
direction. Trades in one pair never overlap. Each trade uses 5% of capital and at
most 20 run at once. Taker fee on both sides and funding while held. A trade's
result is booked on its exit day.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.portfolio import HOLDOUT_LABEL, LEVERAGES, leverage_stats, parse_windows
from research.signal_scan import (candle_signals, indicator_signals, level_signals, market_signals,
                                  non_overlapping)

SLOT = 0.05
MAX_OPEN = 20
MINUTES = {"1h": 60, "4h": 240, "1d": 1440}


def pair_trades(df: pd.DataFrame, mask: np.ndarray, horizon: int, direction: int, rates: pd.Series,
                fee: float) -> pd.DataFrame:
    opens = df["open"].to_numpy(float)
    dates = pd.DatetimeIndex(df["date"])
    valid = np.flatnonzero(mask[: len(df) - horizon - 1])
    keep = non_overlapping(valid, horizon + 1)
    if not len(keep):
        return pd.DataFrame()
    entry_at, exit_at = dates[keep + 1], dates[keep + 1 + horizon]
    gross = direction * (opens[keep + 1 + horizon] / opens[keep + 1] - 1)
    funding = np.zeros(len(keep))
    if len(rates):
        cumulative = rates.sort_index().cumsum()

        def paid(times: pd.DatetimeIndex) -> np.ndarray:
            idx = cumulative.index.searchsorted(times, side="right") - 1
            return np.where(idx >= 0, cumulative.to_numpy()[np.clip(idx, 0, None)], 0.0)

        funding = paid(exit_at) - paid(entry_at)
    net = gross - direction * funding - 2 * fee
    return pd.DataFrame({"entry": entry_at, "exit": exit_at, "net": net})


def book(trades: pd.DataFrame) -> pd.DataFrame:
    trades = trades.sort_values("entry").reset_index(drop=True)
    open_exits: list = []
    taken = []
    for row in trades.itertuples():
        open_exits = [e for e in open_exits if e > row.entry]
        if len(open_exits) >= MAX_OPEN:
            continue
        open_exits.append(row.exit)
        taken.append(row.Index)
    return trades.loc[taken]


def window_stats(daily: pd.Series, trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    series = daily.reindex(days).fillna(0.0)
    inside = trades[(trades["exit"] >= start) & (trades["exit"] < end)]
    std = series.std(ddof=1)
    curve = series.cumsum()
    return {
        "trades": int(len(inside)),
        "return": float(series.sum()),
        "sharpe": float(series.mean() / std * math.sqrt(365)) if std > 0 else 0.0,
        "max_drawdown": float((curve - curve.cummax()).min()),
        "win_rate": float((inside["net"] > 0).mean()) if len(inside) else None,
        "avg_net": float(inside["net"].mean()) if len(inside) else None,
        "leverage": {str(lev): leverage_stats(series, lev) for lev in LEVERAGES},
    }


def run_signal(args, signal: str, timeframe: str, horizon: int, direction: int, months: dict) -> pd.DataFrame:
    frames = []
    bars_per_day = 1440 // MINUTES[timeframe]
    for pair in args.pairs:
        stem = pair.replace("/", "_").replace(":", "_")
        path = args.datadir / "futures" / f"{stem}-{timeframe}-futures.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path).reset_index(drop=True)
        if len(df) < 300:
            continue
        if signal.startswith("cdl_"):
            signals = candle_signals(df)
        else:
            signals = {**indicator_signals(df), **level_signals(df, args.datadir, pair, bars_per_day),
                       **market_signals(df, args.datadir, args.datadir / "none", pair, bars_per_day)}
        if signal not in signals:
            continue
        member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(dtype=bool)
        mask = signals[signal].fillna(False).to_numpy(dtype=bool) & member
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists() else pd.Series(dtype=float)
        trades = pair_trades(df, mask, horizon, direction, rates, args.fee)
        if len(trades):
            frames.append(trades.assign(pair=pair))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["entry", "exit", "net", "pair"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trade-level test of confirmed scan signals.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--fee", type=float, required=True)
    parser.add_argument("--holdout", help="signal|timeframe|horizon chosen by the protocol rule")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--only", help="signal|timeframe|horizon to rerun outside the holdout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    confirmed = [c for c in json.loads(args.scan.read_text(encoding="utf-8"))["candidates"] if c["confirmed"]]
    if HOLDOUT_LABEL in windows:
        previous = json.loads(args.previous.read_text(encoding="utf-8"))
        if args.holdout != previous.get("holdout_choice"):
            raise SystemExit("holdout needs the signal the protocol rule chose in the earlier run")
        confirmed = [c for c in confirmed if f"{c['signal']}|{c['timeframe']}|{c['horizon']}" == args.holdout]
    elif args.only:
        confirmed = [c for c in confirmed if f"{c['signal']}|{c['timeframe']}|{c['horizon']}" == args.only]
    report: dict = {"signals": {}}
    for c in confirmed:
        key = f"{c['signal']}|{c['timeframe']}|{c['horizon']}"
        direction = 1 if c["direction"] == "long" else -1
        trades = book(run_signal(args, c["signal"], c["timeframe"], int(c["horizon"]), direction, months))
        daily = (trades.assign(day=pd.to_datetime(trades["exit"]).dt.floor("D"))
                 .groupby("day")["net"].sum() * SLOT) if len(trades) else pd.Series(dtype=float)
        trades["exit"] = pd.to_datetime(trades["exit"])
        stats = {w: window_stats(daily, trades, *span) for w, span in windows.items()}
        report["signals"][key] = {"direction": c["direction"], "windows": stats}
        print(key, c["direction"], " ".join(f"{w}: n={m['trades']} ret={m['return']:+.3f} sh={m['sharpe']:+.2f}"
                                            for w, m in stats.items()), flush=True)
    if HOLDOUT_LABEL not in windows and not args.only:
        eligible = [(v["windows"]["development"]["trades"], k) for k, v in report["signals"].items()
                    if all(v["windows"][w]["return"] > 0 and v["windows"][w]["sharpe"] >= 0.5
                           for w in ("development", "validation"))]
        report["holdout_choice"] = max(eligible)[1] if eligible else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
