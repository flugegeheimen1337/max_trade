"""Percent targets, a smaller stake, and RSI plus the range together (docs/futures-iteration-18-protocol.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.bybit_history import resample
from research.pace import (BAR, DAILY_CAP, TIMEFRAMES, _passes, account, build_trades, rsi,
                           signal_frames)

EXITS = (("tp1", 0.01, 0.01), ("tp2", 0.02, 0.01))
MARGINS = (("m1", 0.01), ("m5", 0.05))


def both_signal(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Range break only when RSI(14) on the same close is on the trade's side of 50."""
    close = df["close"]
    value = rsi(close)
    box = (df["high"].rolling(20).max() - df["low"].rolling(20).min()) / close
    tight = box.shift(1) < box.shift(1).rolling(100).median()
    upper, lower = df["high"].rolling(20).max().shift(1), df["low"].rolling(20).min().shift(1)
    long_ = tight & (close > upper) & (close.shift(1) <= upper) & (value < 50)
    short = tight & (close < lower) & (close.shift(1) >= lower) & (value > 50)
    long_idx = np.flatnonzero(long_.fillna(False).to_numpy())
    short_idx = np.flatnonzero(short.fillna(False).to_numpy())
    idx = np.concatenate([long_idx, short_idx])
    sign = np.concatenate([np.ones(len(long_idx)), -np.ones(len(short_idx))])
    return idx, sign


def _signals(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {name: (idx, sign) for name, (idx, sign, _dist) in signal_frames(df).items()}
    out["both"] = both_signal(df)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Percent targets and a smaller stake.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--holdout")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from research.portfolio import HOLDOUT_LABEL, parse_windows

    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    if HOLDOUT_LABEL in windows:
        choice = json.loads(args.previous.read_text(encoding="utf-8")).get("holdout_choice")
        if not choice or args.holdout != choice:
            raise SystemExit(f"holdout is reserved for the protocol's choice: {choice}")
    wanted = args.holdout
    books: dict[str, list[pd.DataFrame]] = {}
    intraday = sorted((args.datadir / "intraday").glob("*-5m-futures.feather"))
    hourly = sorted((args.datadir / "futures").glob("*-1h-futures.feather"))
    stems = {path.name.split("-")[0] for path in intraday} | {path.name.split("-")[0] for path in hourly}
    empty_rates = pd.Series(dtype=float)
    for n, stem in enumerate(sorted(stems), 1):
        pair = stem.replace("_USDT_USDT", "/USDT:USDT")
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists() else empty_rates
        five_path = args.datadir / "intraday" / f"{stem}-5m-futures.feather"
        five = pd.read_feather(five_path) if five_path.exists() else None
        frames = {}
        if five is not None and len(five) >= 150:
            frames["5m"] = five.reset_index(drop=True)
            frames["15m"] = resample(five, "15min").reset_index(drop=True)
        for timeframe in ("1h", "4h"):
            path = args.datadir / "futures" / f"{stem}-{timeframe}-futures.feather"
            if path.exists():
                frame = pd.read_feather(path).reset_index(drop=True)
                if len(frame) >= 150:
                    frames[timeframe] = frame
        for timeframe, df in frames.items():
            if wanted and not wanted.startswith(timeframe):
                continue
            member = df["date"].dt.strftime("%Y-%m").map(lambda month: pair in months.get(month, ())).to_numpy(bool)
            for name, (idx, sign) in _signals(df).items():
                keep = member[idx] if len(idx) else np.array([], dtype=bool)
                idx, sign = idx[keep], sign[keep]
                ones = np.ones(len(idx))
                for exit_name, tp, sl in EXITS:
                    key = f"{timeframe}_{name}_{exit_name}"
                    if wanted and key != wanted:
                        continue
                    trades = build_trades(df, idx, sign, ones, rates, pair, BAR[timeframe], tp_frac=tp, sl_frac=sl)
                    if len(trades):
                        books.setdefault(key, []).append(trades)
        if n % 40 == 0:
            print(f"pairs {n}/{len(stems)}", flush=True)
    report: dict = {"configs": {}}
    for key, parts in sorted(books.items()):
        trades = pd.concat(parts, ignore_index=True)
        result = {}
        for label, span in windows.items():
            for margin_name, margin in MARGINS:
                result[f"{label}_{margin_name}"] = account(trades, *span, DAILY_CAP, margin=margin)
        report["configs"][key] = result
        bits = []
        for label in windows:
            row = result[f"{label}_m1"]
            bits.append(f"{label[:4]} /d={row['per_day']:.1f} net={row['avg_net'] or 0:+.3%} "
                        f"m1={row['return']:+.0%} m5={result[f'{label}_m5']['return']:+.0%} liq={row['liquidations']}")
        print(key, " | ".join(bits), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = [(result["discovery_m1"]["t_daily"], key) for key, result in report["configs"].items()
                   if _passes(result["discovery_m1"]) and _passes(result["validation_m1"])]
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
