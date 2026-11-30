"""Five pre-registered cells on Binance 1% book depth. Not the best bid or ask.

The holdout is not scored. Touch imbalance, microprice and spread are not
reconstructed from these percentage buckets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import WINDOWS
from research.flow import (
    _passes,
    _summary,
    _trades,
    funding_per_bar,
    load_funding,
    load_klines,
)

PAST = 30 * 96
MIN_PAST = 500
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT")


def load_depth(path: Path, index: pd.DatetimeIndex) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size < 10:
        return pd.DataFrame(index=index, columns=["bid1", "ask1"], dtype=float)
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date_ms"], unit="ms", utc=True)
    out = frame.set_index("date")[["bid1", "ask1"]].astype(float)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.reindex(index)


def _rules(price: pd.DataFrame, depth: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    bid = depth["bid1"]
    ask = depth["ask1"]
    total = (bid + ask).replace(0, np.nan)
    imbalance = (bid - ask) / total
    ret = price["close"].pct_change()
    past_total = total.rolling(PAST, min_periods=MIN_PAST).quantile(0.01).shift(1)
    scale = total / total.rolling(PAST, min_periods=MIN_PAST).median().shift(1)
    impact = ret.abs() / scale.replace(0, np.nan)
    impact_q = impact.rolling(PAST, min_periods=MIN_PAST).quantile(0.99).shift(1)
    imb = ((imbalance >= 0.3).astype(float) - (imbalance <= -0.3).astype(float)).to_numpy()
    imb_mask = np.isfinite(imb) & (imb != 0)
    exhaust = (total.le(past_total) & ret.abs().ge(0.003)).fillna(False).to_numpy()
    sign = np.sign(ret.to_numpy())
    hit = (impact.ge(impact_q)).fillna(False).to_numpy() & np.isfinite(sign) & (sign != 0)
    return [
        ("imbalance_15m", imb_mask, imb, 1),
        ("imbalance_1h", imb_mask, imb, 4),
        ("exhaust_fade_15m", exhaust & np.isfinite(sign) & (sign != 0), -sign, 1),
        ("exhaust_follow_15m", exhaust & np.isfinite(sign) & (sign != 0), sign, 1),
        ("impact_fade_15m", hit, -sign, 1),
    ]


def run(binance: Path, flow_dir: Path, funding_dir: Path) -> dict:
    report = {"holdout_loaded": False, "candidate": False, "cells": {}, "symbols": {}}
    pooled: dict[str, list[dict]] = {}
    for symbol in SYMBOLS:
        price = load_klines(binance / "klines", symbol, "15m")
        depth = load_depth(flow_dir / f"depth-{symbol}.csv", price.index)
        report["symbols"][symbol] = {"price_bars": int(price["close"].notna().sum()),
                                     "depth_bars": int(depth["bid1"].notna().sum())}
        if price.empty or depth["bid1"].notna().sum() < MIN_PAST:
            continue
        fund = funding_per_bar(load_funding(funding_dir, symbol), price.index)
        opens = price["open"].to_numpy(dtype=float)
        for name, mask, direction, horizon in _rules(price, depth):
            rows = _trades(mask, direction, opens, horizon, fund, price.index)
            for row in rows:
                row["symbol"] = symbol
            pooled.setdefault(name, []).extend(rows)
        print(symbol, report["symbols"][symbol], flush=True)
    passed = False
    for name, rows in pooled.items():
        cell = {label: _summary(rows, *span) for label, span in WINDOWS.items()}
        cell["passed"] = _passes(cell, 3.5)
        cell["candidate"] = False
        passed = passed or cell["passed"]
        report["cells"][name] = cell
    report["any_passed"] = passed
    report["research_paused"] = not passed
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="1% depth cells. No holdout.")
    parser.add_argument("--binance", type=Path, required=True)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--funding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.binance, args.flow, args.funding)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"any_passed": report["any_passed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
