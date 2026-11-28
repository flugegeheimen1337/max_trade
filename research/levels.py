"""Support/resistance levels traded with 1R risk and up to 10x (docs/futures-iteration-15-protocol.md)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.bybit_history import resample
from research.events import FEE
from research.intraday import atr, bracket_trades
from research.portfolio import HOLDOUT_LABEL, parse_windows

PIVOT = 5
TOLERANCE = 0.003
LIFETIME = pd.Timedelta(days=30)
RETEST_BARS = 24
RETEST_ZONE = 0.002
TOUCH_ZONE = 0.001
MAX_BARS = 48
RISK = 0.01
MAX_LEVERAGE = 10.0
STRATEGIES = ("break", "retest", "reject")
REWARDS = (2, 3)
BAR = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4),
       "1d": pd.Timedelta(days=1)}


def find_levels(df: pd.DataFrame) -> list[tuple[int, float]]:
    """(confirmation bar, price) of pivots with another pivot within TOLERANCE in the prior 30 days."""
    window = 2 * PIVOT + 1
    highs = df["high"] == df["high"].rolling(window, center=True).max()
    lows = df["low"] == df["low"].rolling(window, center=True).min()
    pivots = sorted([(j + PIVOT, df["high"].iat[j]) for j in np.flatnonzero(highs.to_numpy())] +
                    [(j + PIVOT, df["low"].iat[j]) for j in np.flatnonzero(lows.to_numpy())])
    pivots = [(c, p) for c, p in pivots if c < len(df)]
    dates = df["date"].to_numpy()
    out = []
    for n, (c, price) in enumerate(pivots):
        earliest = dates[c] - np.timedelta64(30, "D")
        for m in range(n - 1, -1, -1):
            c2, p2 = pivots[m]
            if dates[c2] < earliest:
                break
            if abs(p2 / price - 1) <= TOLERANCE:
                out.append((c, float(price)))
                break
    return out


def level_events(df: pd.DataFrame, levels: list[tuple[int, float]], width: np.ndarray) -> dict[str, list]:
    """Per strategy: (signal bar, direction, stop price) for the first event on each level."""
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    dates = df["date"].to_numpy()
    events: dict[str, list] = {s: [] for s in STRATEGIES}
    for c, price in levels:
        end = int(np.searchsorted(dates, dates[c] + LIFETIME.to_numpy()))
        if c + 2 >= min(end, len(df)) or not width[c] > 0:
            continue
        side = 1 if close[c] < price else -1
        span = np.arange(c + 1, min(end, len(df)))
        beyond = (close[span] - price) * side > 0
        broken = span[beyond][0] if beyond.any() else None
        before = span if broken is None else span[span < broken]
        if len(before):
            if side > 0:
                touch = (high[before] >= price * (1 - TOUCH_ZONE)) & (close[before] < price) & (close[before - 1] < price)
            else:
                touch = (low[before] <= price * (1 + TOUCH_ZONE)) & (close[before] > price) & (close[before - 1] > price)
            if touch.any():
                k = before[touch][0]
                events["reject"].append((k, -side, price + side * 0.5 * width[k]))
        if broken is None:
            continue
        b = broken
        events["break"].append((b, side, price - side * width[b]))
        for k in range(b + 1, min(b + 1 + RETEST_BARS, len(df))):
            if (close[k] - price) * side <= 0:
                break
            near = low[k] <= price * (1 + RETEST_ZONE) if side > 0 else high[k] >= price * (1 - RETEST_ZONE)
            if near:
                extreme = min(low[k], price) if side > 0 else max(high[k], price)
                events["retest"].append((k, side, extreme - side * 0.5 * width[k]))
                break
    return events


def pair_trades(df: pd.DataFrame, rates: pd.Series, pair: str, member: np.ndarray, timeframe: str) -> dict[str, pd.DataFrame]:
    width = atr(df)
    opens = df["open"].to_numpy(float)
    events = level_events(df, find_levels(df), width)
    out = {}
    for strategy, items in events.items():
        items = sorted({(k, d, s) for k, d, s in items if member[k] and k + 1 < len(df)})
        if not items:
            continue
        k = np.array([i[0] for i in items])
        d = np.array([i[1] for i in items], dtype=float)
        stop = np.array([i[2] for i in items])
        distance = (opens[k + 1] - stop) * d
        valid = distance > 0
        for reward in REWARDS:
            trades = bracket_trades(df, k[valid] + 1, d[valid], distance[valid], rates, pair, BAR[timeframe],
                                    reward=reward, max_bars=MAX_BARS)
            out[f"{timeframe}_{strategy}_{reward}R"] = trades
    return out


def equity_curve(trades: pd.DataFrame, start: float = 1000.0) -> tuple[pd.Series, int]:
    """Realised equity per exit with 1% risk per trade and total notional capped at 10x equity."""
    trades = trades.sort_values("entry")
    equity, opened, skipped = start, [], 0
    marks = []
    for row in trades.itertuples():
        still = []
        for exit_time, notional, pnl in sorted(opened):
            if exit_time <= row.entry:
                equity += pnl
                marks.append((exit_time, equity))
            else:
                still.append((exit_time, notional, pnl))
        opened = still
        notional = RISK * equity / row.risk
        if sum(n for _, n, _ in opened) + notional > MAX_LEVERAGE * equity or equity <= 0:
            skipped += 1
            continue
        opened.append((row.exit, notional, notional * row.net))
    for exit_time, _, pnl in sorted(opened):
        equity += pnl
        marks.append((exit_time, equity))
    curve = pd.Series([e for _, e in marks], index=pd.DatetimeIndex([t for t, _ in marks]))
    return curve, skipped


def window_stats(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    inside = trades[(trades["exit"] >= start) & (trades["exit"] < end)]
    if not len(inside):
        return {"trades": 0, "avg_r": None, "t_daily": 0.0, "return": 0.0}
    r = inside["net"] / inside["risk"]
    daily_r = r.groupby(inside["exit"].dt.floor("D")).sum()
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    curve, skipped = equity_curve(inside)
    daily_equity = curve.groupby(curve.index.floor("D")).last().reindex(days).ffill().fillna(1000.0)
    day_pnl = daily_equity.diff().fillna(daily_equity.iloc[0] - 1000.0)
    week_pnl = daily_equity.resample("W").last().diff().fillna(daily_equity.resample("W").last().iloc[0] - 1000.0)
    std = daily_r.std(ddof=1)
    return {
        "trades": int(len(inside)), "skipped": skipped,
        "avg_r": float(r.mean()), "win_rate": float((r > 0).mean()),
        "avg_risk_pct": float(inside["risk"].mean() * 100),
        "fee_in_r": float((2 * FEE / inside["risk"]).mean()),
        "t_daily": float(daily_r.mean() / std * math.sqrt(len(daily_r))) if len(daily_r) > 2 and std > 0 else 0.0,
        "return": float(curve.iloc[-1] / 1000.0 - 1) if len(curve) else 0.0,
        "max_drawdown": float((curve / curve.cummax() - 1).min()) if len(curve) else 0.0,
        "positive_days": float((day_pnl[day_pnl != 0] > 0).mean()) if (day_pnl != 0).any() else None,
        "positive_weeks": float((week_pnl[week_pnl != 0] > 0).mean()) if (week_pnl != 0).any() else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Support/resistance level strategies.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True, help="label=span; 15m uses discovery from 2024")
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
    timeframes = ("15m", "1h", "4h") if not args.holdout else (args.holdout.split("_")[0],)
    configs: dict[str, list[pd.DataFrame]] = {}
    for n, pair in enumerate(sorted({p for members in months.values() for p in members}), 1):
        stem = pair.replace("/", "_").replace(":", "_")
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        for tf in timeframes:
            if tf == "15m":
                path = args.datadir / "intraday" / f"{stem}-5m-futures.feather"
                if not path.exists():
                    continue
                df = resample(pd.read_feather(path), "15min").reset_index(drop=True)
            else:
                path = args.datadir / "futures" / f"{stem}-{tf}-futures.feather"
                if not path.exists():
                    continue
                df = pd.read_feather(path).reset_index(drop=True)
            if len(df) < 500:
                continue
            member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
            for key, trades in pair_trades(df, rates, pair, member, tf).items():
                configs.setdefault(key, []).append(trades)
        if n % 40 == 0:
            print(f"pairs {n}", flush=True)
    if args.holdout:
        configs = {k: v for k, v in configs.items() if k == args.holdout}
    report: dict = {"configs": {}}
    for key, parts in sorted(configs.items()):
        trades = pd.concat([p for p in parts if len(p)], ignore_index=True)
        tf = key.split("_")[0]
        spans = dict(windows)
        if tf == "15m":
            spans.pop("early", None)
            if "discovery" in spans:
                spans["discovery"] = (max(spans["discovery"][0], pd.Timestamp("2024-01-01", tz="UTC")),
                                      spans["discovery"][1])
        result = {w: window_stats(trades, *span) for w, span in spans.items()}
        report["configs"][key] = result
        print(key, " | ".join(f"{w[:4]} n={m['trades']} R={m['avg_r'] or 0:+.3f} t={m['t_daily']:+.1f} "
                              f"ret={m['return']:+.0%} dd={m.get('max_drawdown', 0):.0%} "
                              f"days+={m.get('positive_days') or 0:.0%} weeks+={m.get('positive_weeks') or 0:.0%}"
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
