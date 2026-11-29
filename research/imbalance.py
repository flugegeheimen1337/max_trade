"""Stop sweeps and three-candle imbalances (docs/futures-iteration-16-protocol.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.events import FEE
from research.intraday import atr, bracket_trades
from research.levels import BAR, MAX_BARS, window_stats
from research.portfolio import HOLDOUT_LABEL, parse_windows

PIVOT = 5
MAKER = 0.0002
SETUPS = ("sweep", "sweep_fvg", "fvg")
TIMEFRAMES = ("1h", "4h", "1d")


def pivots(df: pd.DataFrame) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Confirmed swing lows and highs: (confirmation bar, price)."""
    window = 2 * PIVOT + 1
    lows = df["low"] == df["low"].rolling(window, center=True).min()
    highs = df["high"] == df["high"].rolling(window, center=True).max()
    low_at = [(j + PIVOT, float(df["low"].iat[j])) for j in np.flatnonzero(lows.to_numpy()) if j + PIVOT < len(df)]
    high_at = [(j + PIVOT, float(df["high"].iat[j])) for j in np.flatnonzero(highs.to_numpy()) if j + PIVOT < len(df)]
    return low_at, high_at


def gaps(df: pd.DataFrame, width: np.ndarray) -> list[tuple[int, int, float, float, int]]:
    """(bar, direction, bottom, top, first bar that touches the zone or len(df))."""
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    found = []
    for i in range(2, len(df)):
        if not width[i - 1] > 0 or high[i - 1] - low[i - 1] < width[i - 1]:
            continue
        if low[i] > high[i - 2]:
            found.append((i, 1, float(high[i - 2]), float(low[i])))
        elif high[i] < low[i - 2]:
            found.append((i, -1, float(high[i]), float(low[i - 2])))
    out = []
    for i, direction, bottom, top in found:
        if direction > 0:
            hit = np.flatnonzero(low[i + 1:] <= top)
        else:
            hit = np.flatnonzero(high[i + 1:] >= bottom)
        out.append((i, direction, bottom, top, i + 1 + int(hit[0]) if len(hit) else len(df)))
    return out


def _until(dates: np.ndarray, start: int, lifetime: pd.Timedelta) -> int:
    return int(np.searchsorted(dates, dates[start] + lifetime.to_numpy()))


def events_for(df: pd.DataFrame) -> dict[str, list[tuple[int, float, float]]]:
    """Signal bar, direction and stop for each setup. Only information known at that close."""
    width = atr(df)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    dates = df["date"].to_numpy()
    life = pd.Timedelta(days=30)
    low_pivots, high_pivots = pivots(df)
    zones = gaps(df, width)
    sweep: list[tuple[int, float, float]] = []
    combo: list[tuple[int, float, float]] = []
    for confirm, price in low_pivots:
        end = _until(dates, confirm, life)
        for k in range(confirm + 1, min(end, len(df))):
            if low[k] < price and close[k] > price:
                sweep.append((k, 1.0, low[k]))
                if _magnet(zones, k, 1, close[k], width[k], dates):
                    combo.append((k, 1.0, low[k]))
                break
    for confirm, price in high_pivots:
        end = _until(dates, confirm, life)
        for k in range(confirm + 1, min(end, len(df))):
            if high[k] > price and close[k] < price:
                sweep.append((k, -1.0, high[k]))
                if _magnet(zones, k, -1, close[k], width[k], dates):
                    combo.append((k, -1.0, high[k]))
                break
    refill: list[tuple[int, float, float]] = []
    for i, direction, bottom, top, _touch in zones:
        end = min(i + 31, len(df))
        for k in range(i + 1, end):
            if direction > 0:
                if low[k] < bottom:
                    break
                if low[k] <= top and close[k] > top:
                    refill.append((k, 1.0, bottom))
                    break
            else:
                if high[k] > top:
                    break
                if high[k] >= bottom and close[k] < bottom:
                    refill.append((k, -1.0, top))
                    break
    return {"sweep": sweep, "sweep_fvg": combo, "fvg": refill}


def _magnet(zones, bar: int, direction: int, price: float, width: float, dates: np.ndarray) -> bool:
    if not width > 0:
        return False
    earliest = dates[bar] - np.timedelta64(30, "D")
    for i, zone_direction, bottom, top, touched in zones:
        if i >= bar or zone_direction != direction or dates[i] < earliest or touched <= bar:
            continue
        if direction > 0 and bottom > price and bottom - price <= 3 * width:
            return True
        if direction < 0 and top < price and price - top <= 3 * width:
            return True
    return False


def pair_setups(df: pd.DataFrame, rates: pd.Series, pair: str, member: np.ndarray, timeframe: str) -> dict[str, pd.DataFrame]:
    opens = df["open"].to_numpy(float)
    out = {}
    for name, items in events_for(df).items():
        items = sorted({(k, d, s) for k, d, s in items if member[k] and k + 1 < len(df)})
        if not items:
            continue
        k = np.array([i[0] for i in items])
        direction = np.array([i[1] for i in items])
        stop = np.array([i[2] for i in items])
        distance = (opens[k + 1] - stop) * direction
        valid = distance > 0
        trades = bracket_trades(df, k[valid] + 1, direction[valid], distance[valid], rates, pair,
                                BAR[timeframe], reward=2.0, max_bars=MAX_BARS)
        out[f"{timeframe}_{name}"] = trades
    return out


def with_maker(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    stats = window_stats(trades, start, end)
    inside = trades[(trades["exit"] >= start) & (trades["exit"] < end)]
    if len(inside):
        stats["avg_r_maker"] = float(((inside["net"] + FEE - MAKER) / inside["risk"]).mean())
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stop sweep and imbalance test.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--holdout")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    if HOLDOUT_LABEL in windows:
        choice = json.loads(args.previous.read_text(encoding="utf-8")).get("holdout_choice")
        if not choice or args.holdout != choice:
            raise SystemExit(f"holdout is reserved for the protocol's choice: {choice}")
    timeframes = (args.holdout.split("_")[0],) if args.holdout else TIMEFRAMES
    configs: dict[str, list[pd.DataFrame]] = {}
    pairs = sorted({p for members in months.values() for p in members})
    for n, pair in enumerate(pairs, 1):
        stem = pair.replace("/", "_").replace(":", "_")
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        for tf in timeframes:
            path = args.datadir / "futures" / f"{stem}-{tf}-futures.feather"
            if not path.exists():
                continue
            df = pd.read_feather(path).reset_index(drop=True)
            if len(df) < 100:
                continue
            member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
            for key, trades in pair_setups(df, rates, pair, member, tf).items():
                configs.setdefault(key, []).append(trades)
        if n % 40 == 0:
            print(f"pairs {n}/{len(pairs)}", flush=True)
    if args.holdout:
        configs = {k: v for k, v in configs.items() if k == args.holdout}
    report: dict = {"configs": {}}
    for key, parts in sorted(configs.items()):
        trades = pd.concat([p for p in parts if len(p)], ignore_index=True)
        result = {w: with_maker(trades, *span) for w, span in windows.items()}
        report["configs"][key] = result
        print(key, " | ".join(
            f"{w[:4]} n={m['trades']} R={m['avg_r'] or 0:+.3f} maker={m.get('avg_r_maker') or 0:+.3f} "
            f"t={m['t_daily']:+.1f} ret={m['return']:+.0%} days+={m.get('positive_days') or 0:.0%}"
            for w, m in result.items()), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = [(r["discovery"]["t_daily"], k) for k, r in report["configs"].items()
                   if all((r[w]["avg_r"] or 0) > 0 and r[w]["t_daily"] >= 2 and r[w]["return"] > 0
                          for w in ("discovery", "validation"))]
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
