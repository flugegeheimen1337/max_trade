"""Level breakouts and false breakouts on 5m and 15m (docs/futures-iteration-13-protocol.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.bybit_history import resample
from research.events import FEE, funding_between, make_trades, window_stats
from research.portfolio import HOLDOUT_LABEL, parse_windows
from research.signal_scan import _cross_down, _cross_up, volume_profile

MAKER = 0.0002
TIMEFRAMES = {"5m": 12, "15m": 4}
LEVELS = ("donchian", "prev_day", "vah_val")
MODES = ("break", "fade")
EXITS = ("h12", "bracket")
MAX_BARS = 48


def levels(df: pd.DataFrame, kind: str, per_hour: int) -> tuple[pd.Series, pd.Series]:
    day = 24 * per_hour
    if kind == "donchian":
        return df["high"].rolling(day).max().shift(1), df["low"].rolling(day).min().shift(1)
    if kind == "prev_day":
        days = df["date"].dt.floor("D")
        daily = df.groupby(days).agg(high=("high", "max"), low=("low", "min")).shift(1)
        return days.map(daily["high"]), days.map(daily["low"])
    vp = volume_profile(df, day, per_hour)
    return vp["vah"], vp["val"]


def signals(df: pd.DataFrame, upper: pd.Series, lower: pd.Series, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Bar positions deciding at their close, and the trade direction for each."""
    close, high, low = df["close"], df["high"], df["low"]
    if mode == "break":
        up, down = _cross_up(close, upper), _cross_down(close, lower)
        long_, short = up, down
    else:
        long_ = (low < lower) & (close > lower) & (close.shift(1) > lower)
        short = (high > upper) & (close < upper) & (close.shift(1) < upper)
    long_idx = np.flatnonzero(long_.fillna(False).to_numpy())
    short_idx = np.flatnonzero(short.fillna(False).to_numpy())
    idx = np.concatenate([long_idx, short_idx])
    sign = np.concatenate([np.ones(len(long_idx)), -np.ones(len(short_idx))])
    return idx, sign


def atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean().to_numpy()


def bracket_trades(df: pd.DataFrame, entry_idx: np.ndarray, sign: np.ndarray, width: np.ndarray,
                   rates: pd.Series, pair: str, bar: pd.Timedelta, reward: float = 2.0,
                   max_bars: int = MAX_BARS) -> pd.DataFrame:
    """Take profit `reward` widths, stop 1 width, at most `max_bars`; a bar touching both counts as the stop."""
    order = np.argsort(entry_idx, kind="stable")
    entry_idx, sign, width = entry_idx[order], sign[order], width[order]
    opens, highs, lows = (df[c].to_numpy(float) for c in ("open", "high", "low"))
    dates = pd.DatetimeIndex(df["date"])
    rows, free_from = [], -1
    for e, d, w in zip(entry_idx, sign, width):
        if e < free_from or e >= len(df) - 1 or not w > 0:
            continue
        entry = opens[e]
        stop, target = entry - d * w, entry + reward * d * w
        end = min(e + max_bars, len(df) - 1)
        hi, lo = highs[e:end], lows[e:end]
        stop_hit = lo <= stop if d > 0 else hi >= stop
        target_hit = hi >= target if d > 0 else lo <= target
        first_stop = np.argmax(stop_hit) if stop_hit.any() else None
        first_target = np.argmax(target_hit) if target_hit.any() else None
        if first_stop is not None and (first_target is None or first_stop <= first_target):
            k = first_stop
            gap = opens[e + k]
            price = min(stop, gap) if d > 0 else max(stop, gap)
            exit_bar, exit_time = e + k + 1, dates[e + k] + bar
        elif first_target is not None:
            k = first_target
            price, exit_bar, exit_time = target, e + k + 1, dates[e + k] + bar
        else:
            price, exit_bar, exit_time = opens[end], end, dates[end]
        rows.append((dates[e], exit_time, d, d * (price / entry - 1), w / entry))
        free_from = exit_bar
    if not rows:
        return pd.DataFrame(columns=["entry", "exit", "net", "direction", "pair"])
    out = pd.DataFrame(rows, columns=["entry", "exit", "direction", "gross", "risk"])
    paid = funding_between(rates, pd.DatetimeIndex(out["entry"]), pd.DatetimeIndex(out["exit"]))
    out["net"] = out["gross"] - out["direction"] * paid - 2 * FEE
    out["pair"] = pair
    return out.drop(columns="gross")


def run_pair(path: Path, pair: str, rates: pd.Series, months: dict, configs: dict, moves: dict) -> None:
    base = pd.read_feather(path).reset_index(drop=True)
    if len(base) < 2000:
        return
    for tf, per_hour in TIMEFRAMES.items():
        df = base if tf == "5m" else resample(base, "15min").reset_index(drop=True)
        bar = pd.Timedelta(minutes=60 // per_hour)
        member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
        body = (df["close"] / df["open"] - 1).abs()
        moves.setdefault(tf, []).append(body[member].to_numpy())
        width = atr(df)
        for kind in LEVELS:
            upper, lower = levels(df, kind, per_hour)
            for mode in MODES:
                idx, sign = signals(df, upper, lower, mode)
                keep = member[idx]
                idx, sign = idx[keep], sign[keep]
                for exit_rule in EXITS:
                    key = f"{tf}_{kind}_{mode}_{exit_rule}"
                    if exit_rule == "h12":
                        trades = make_trades(df, idx + 1, 12, sign, rates, pair)
                    else:
                        trades = bracket_trades(df, idx + 1, sign, width[idx], rates, pair, bar)
                    configs.setdefault(key, []).append(trades)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Intraday level breakout test.")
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
    configs: dict[str, list[pd.DataFrame]] = {}
    moves: dict[str, list[np.ndarray]] = {}
    files = sorted((args.datadir / "intraday").glob("*-5m-futures.feather"))
    for n, path in enumerate(files, 1):
        stem = path.name.removesuffix("-5m-futures.feather")
        pair = stem.replace("_USDT_USDT", "/USDT:USDT")
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        run_pair(path, pair, rates, months, configs, moves)
        if n % 20 == 0:
            print(f"pairs {n}/{len(files)}", flush=True)
    if args.holdout:
        configs = {k: v for k, v in configs.items() if k == args.holdout}
    report: dict = {"bar_move": {tf: float(np.concatenate(v).mean()) for tf, v in moves.items()}, "configs": {}}
    print("mean |close/open - 1| per bar:", {k: f"{v:.3%}" for k, v in report["bar_move"].items()})
    for key, parts in sorted(configs.items()):
        parts = [p for p in parts if len(p)]
        trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["entry", "exit", "net", "direction", "pair"])
        result = {}
        for w, span in windows.items():
            stats = window_stats(trades, *span)
            inside = trades[(trades["exit"] >= span[0]) & (trades["exit"] < span[1])]
            stats["avg_gross"] = float(inside["net"].mean() + 2 * FEE) if len(inside) else None
            stats["avg_net_maker_entry"] = float(inside["net"].mean() + FEE - MAKER) if len(inside) else None
            result[w] = stats
        report["configs"][key] = result
        print(key, " | ".join(f"{w[:4]} n={m['trades']} gross={100 * (m['avg_gross'] or 0):+.3f}% "
                              f"net={100 * (m['avg_net'] or 0):+.3f}% t={m['t_daily']:+.1f} ret={m['return']:+.3f}"
                              for w, m in result.items()), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = [(r["discovery"]["t_daily"], k) for k, r in report["configs"].items()
                   if all((r[w]["avg_net"] or 0) > 0 and r[w]["t_daily"] >= 2 and r[w]["return"] > 0
                          for w in ("discovery", "validation"))]
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
