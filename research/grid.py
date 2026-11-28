"""Monthly spot-style grid bot on perpetual candles, no leverage.

Each month, for the largest coins of the month's set: the range is the previous
30 days' low and high, split into geometric cells. A cell holds one unit of
quote capital. Cells fully above the start price begin holding the coin (sell
order at the cell top); the rest hold cash (buy order at the cell bottom).
Inside an hour price moves open -> low -> high -> close for a rising candle and
open -> high -> low -> close otherwise. Fills are maker; the month-end exit is
taker. Funding is paid on the held inventory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.portfolio import metrics, parse_windows


def _path(row) -> tuple[float, float, float, float]:
    o, h, l, c = row
    return (o, l, h, c) if c >= o else (o, h, l, c)


def run_month(hours: pd.DataFrame, funding: pd.Series, low: float, high: float, cells: int,
              maker: float, taker: float) -> pd.Series:
    """Daily equity change of one grid over one month, as a fraction of its capital."""
    levels = np.geomspace(low, high, cells + 1)
    buy, sell = levels[:-1], levels[1:]
    unit = 1.0 / cells
    start = hours["open"].iloc[0]
    holding = buy >= start
    qty = np.where(holding, unit / start, 0.0)
    cash = 1.0 - holding.sum() * unit - holding.sum() * unit * maker
    rates = funding.reindex(hours["date"]).fillna(0.0).to_numpy()
    equity = []
    prices = hours[["open", "high", "low", "close"]].to_numpy(float)
    for i, row in enumerate(prices):
        points = _path(row)
        for a, b in zip(points[:-1], points[1:]):
            if b < a:
                fill = ~holding & (buy < a) & (buy >= b)
                if fill.any():
                    qty[fill] = unit / buy[fill]
                    cash -= fill.sum() * unit * (1 + maker)
                    holding |= fill
            elif b > a:
                fill = holding & (sell > a) & (sell <= b)
                if fill.any():
                    proceeds = qty[fill] * sell[fill]
                    cash += proceeds.sum() * (1 - maker)
                    qty[fill] = 0.0
                    holding &= ~fill
        close = row[3]
        cash -= qty.sum() * close * rates[i]
        equity.append(cash + qty.sum() * close)
    equity[-1] -= qty.sum() * prices[-1][3] * taker
    series = pd.Series(equity, index=hours["date"]).resample("1D").last()
    return series.diff().fillna(series.iloc[0] - 1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monthly grid bot backtest.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--coins", type=int, default=10)
    parser.add_argument("--cells", type=int, default=20)
    parser.add_argument("--maker", type=float, default=0.0002)
    parser.add_argument("--taker", type=float, default=0.00055)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    first = min(a for a, _ in windows.values())
    last = max(b for _, b in windows.values())
    grid_days, hold_days = [], []
    for month, members in months.items():
        start = pd.Timestamp(month + "-01", tz="UTC")
        end = start + pd.offsets.MonthBegin(1)
        if end <= first or start >= last or not members:
            continue
        coins = members[: args.coins]
        grid_parts, hold_parts = {}, {}
        for pair in coins:
            stem = pair.replace("/", "_").replace(":", "_")
            df = pd.read_feather(args.datadir / "futures" / f"{stem}-1h-futures.feather")
            before = df[(df["date"] >= start - pd.Timedelta(days=30)) & (df["date"] < start)]
            hours = df[(df["date"] >= start) & (df["date"] < end)].reset_index(drop=True)
            if len(before) < 24 * 25 or len(hours) < 24:
                continue
            rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
            rates = pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists() else pd.Series(dtype=float)
            grid_parts[pair] = run_month(hours, rates, before["low"].min(), before["high"].max(),
                                         args.cells, args.maker, args.taker)
            daily_close = hours.set_index("date")["close"].resample("1D").last()
            hold = daily_close.pct_change().fillna(daily_close.iloc[0] / hours["open"].iloc[0] - 1)
            hold.iloc[-1] -= args.taker
            hold.iloc[0] -= args.taker
            hold_parts[pair] = hold
        if grid_parts:
            grid_days.append(pd.DataFrame(grid_parts).fillna(0.0).mean(axis=1).rename("gross"))
            hold_days.append(pd.DataFrame(hold_parts).fillna(0.0).mean(axis=1).rename("gross"))
        print(f"{month} coins={len(grid_parts)}", flush=True)
    report = {"cells": args.cells, "coins": args.coins, "maker": args.maker, "taker": args.taker, "results": {}}
    for name, parts in (("grid", grid_days), ("hold", hold_days)):
        daily = pd.concat(parts).to_frame()
        daily["cost"] = 0.0
        daily["turnover"] = 0.0
        report["results"][name] = {w: metrics(daily, *span) for w, span in windows.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, result in report["results"].items():
        print(name, " ".join(f"{w}: ret={m.get('return', 0):+.3f} sh={m.get('sharpe', 0):+.2f} "
                             f"dd={m.get('max_drawdown', 0):+.3f}" for w, m in result.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
