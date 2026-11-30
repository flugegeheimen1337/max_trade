"""Joins of the two surviving signals with fee and funding, plus the recorded book.

The grid is fixed in docs/futures-iteration-19-protocol.md. It does not open the holdout.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.signal_scan import indicator_signals, level_signals, non_overlapping
from research.trade_test import SLOT, book, window_stats

TAKER = 0.00055
MAKER = 0.0002
CELLS = tuple(
    f"{signal}|{fill}|{funding}"
    for signal in ("vah_long", "squeeze_short")
    for fill in ("taker", "maker")
    for funding in ("any", "aligned")
)
SIGNALS = {
    "vah_long": ("1h", 24, 1, "vp_reject_vah"),
    "squeeze_short": ("4h", 4, -1, "squeeze_break_down"),
}


def limit_filled(direction: int, limit: float, nxt_low: float, nxt_high: float) -> bool:
    """A resting limit at the signal close trades only if the next bar reaches it."""
    if direction > 0:
        return nxt_low <= limit
    return nxt_high >= limit


def funding_ok(direction: int, rate: float, mode: str) -> bool:
    if mode == "any":
        return True
    if mode != "aligned":
        raise ValueError(mode)
    if np.isnan(rate):
        return False
    return direction * rate <= 0


def scheme_trades(df: pd.DataFrame, mask: np.ndarray, horizon: int, direction: int, rates: pd.Series,
                  fill: str, funding: str) -> pd.DataFrame:
    """One pair. Entry bar is the bar after the signal. Trades do not overlap."""
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    dates = pd.DatetimeIndex(df["date"])
    rate = rates.reindex(dates).to_numpy(float) if len(rates) else np.full(len(df), np.nan)
    candidates = []
    for i in np.flatnonzero(mask[: len(df) - horizon - 1]):
        if not funding_ok(direction, rate[i], funding):
            continue
        entry_i = i + 1
        if fill == "taker":
            entry_px = opens[entry_i]
            fee = 2 * TAKER
        elif fill == "maker":
            if not limit_filled(direction, closes[i], lows[entry_i], highs[entry_i]):
                continue
            entry_px = closes[i]
            fee = MAKER + TAKER
        else:
            raise ValueError(fill)
        if not entry_px > 0:
            continue
        candidates.append((entry_i, entry_px, fee))
    if not candidates:
        return pd.DataFrame()
    chosen = set(non_overlapping(np.array([c[0] for c in candidates]), horizon + 1).tolist())
    kept = [c for c in candidates if c[0] in chosen]
    entry_at = dates[[c[0] for c in kept]]
    exit_at = dates[[c[0] + horizon for c in kept]]
    entry_px = np.array([c[1] for c in kept])
    fee = np.array([c[2] for c in kept])
    exit_px = opens[[c[0] + horizon for c in kept]]
    gross = direction * (exit_px / entry_px - 1)
    paid = _funding(rates, entry_at, exit_at)
    net = gross - direction * paid - fee
    return pd.DataFrame({"entry": entry_at, "exit": exit_at, "net": net})


def _funding(rates: pd.Series, entry_at: pd.DatetimeIndex, exit_at: pd.DatetimeIndex) -> np.ndarray:
    if not len(rates):
        return np.zeros(len(entry_at))
    cumulative = rates.sort_index().cumsum()

    def paid(times: pd.DatetimeIndex) -> np.ndarray:
        idx = cumulative.index.searchsorted(pd.DatetimeIndex(times), side="right") - 1
        return np.where(idx >= 0, cumulative.to_numpy()[np.clip(idx, 0, None)], 0.0)

    return paid(exit_at) - paid(entry_at)


def book_returns(rows: list[dict], horizon_ms: int, threshold: float = 0.5) -> list[float]:
    """Follow the thicker 0.05% side. Returns are mid to mid, before fees, and do not overlap."""
    by_symbol: dict[str, list[dict]] = {}
    for row in rows:
        bid, ask = row["bid"], row["ask"]
        if row["mid"] <= 0:
            continue
        imbalance = (bid - ask) / (bid + ask) if bid + ask > 0 else 0.0
        by_symbol.setdefault(row["s"], []).append({
            "ts": row["ts"], "mid": row["mid"],
            "sign": np.sign(imbalance) if abs(imbalance) >= threshold else 0.0,
        })
    gross = []
    for series in by_symbol.values():
        series.sort(key=lambda item: item["ts"])
        times = np.array([item["ts"] for item in series])
        next_free = -1
        for item in series:
            if item["sign"] == 0 or item["ts"] < next_free:
                continue
            j = int(np.searchsorted(times, item["ts"] + horizon_ms, side="left"))
            if j >= len(series):
                continue
            gross.append(float(item["sign"] * (series[j]["mid"] / item["mid"] - 1)))
            next_free = series[j]["ts"]
    return gross


def load_book(path: Path) -> list[dict]:
    rows = []
    for file in sorted(path.glob("*.jsonl.gz")):
        with gzip.open(file, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                raw = json.loads(line)
                rows.append({"ts": int(raw["ts"]), "s": raw["s"], "mid": float(raw["mid"]),
                             "bid": float(raw["bid_usd"][0]), "ask": float(raw["ask_usd"][0])})
    return rows


def _signal_mask(df: pd.DataFrame, name: str, datadir: Path, pair: str) -> np.ndarray:
    timeframe, _, _, key = SIGNALS[name]
    if name == "vah_long":
        bars = level_signals(df, datadir, pair, 24)[key]
    else:
        bars = indicator_signals(df)[key]
    return bars.fillna(False).to_numpy(dtype=bool)


def run(datadir: Path, universe: Path, windows: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
        book_dir: Path | None) -> dict:
    if "holdout" in windows:
        raise SystemExit("this grid does not open the holdout")
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    collected = {cell: [] for cell in CELLS}
    stems = sorted({path.name.split("-")[0] for path in (datadir / "futures").glob("*-1h-futures.feather")})
    for n, stem in enumerate(stems, 1):
        pair = stem.replace("_USDT_USDT", "/USDT:USDT")
        hourly = pd.read_feather(datadir / "futures" / f"{stem}-1h-futures.feather").reset_index(drop=True)
        four_path = datadir / "futures" / f"{stem}-4h-futures.feather"
        frames = {"1h": hourly}
        if four_path.exists():
            frames["4h"] = pd.read_feather(four_path).reset_index(drop=True)
        rate_path = datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists() else pd.Series(dtype=float)
        for signal, (timeframe, horizon, direction, _) in SIGNALS.items():
            df = frames.get(timeframe)
            if df is None or len(df) < 300:
                continue
            mask = _signal_mask(df, signal, datadir, pair)
            member = df["date"].dt.strftime("%Y-%m").map(lambda month: pair in months.get(month, ())).to_numpy(bool)
            mask = mask & member
            for fill in ("taker", "maker"):
                for funding in ("any", "aligned"):
                    trades = scheme_trades(df, mask, horizon, direction, rates, fill, funding)
                    if len(trades):
                        collected[f"{signal}|{fill}|{funding}"].append(trades.assign(pair=pair))
        if n % 25 == 0:
            print(f"pairs {n}/{len(stems)}", flush=True)
    report: dict = {"cells": {}}
    for cell, frames_ in collected.items():
        trades = book(pd.concat(frames_, ignore_index=True)) if frames_ else pd.DataFrame(columns=["entry", "exit", "net"])
        if len(trades):
            daily = trades.assign(day=pd.to_datetime(trades["exit"]).dt.floor("D")).groupby("day")["net"].sum() * SLOT
        else:
            daily = pd.Series(dtype=float)
        trades = trades.copy()
        if len(trades):
            trades["exit"] = pd.to_datetime(trades["exit"])
        report["cells"][cell] = {name: window_stats(daily, trades, *span) for name, span in windows.items()}
        print(cell, " ".join(f"{name}: n={stats['trades']} avg={stats['avg_net']}"
                             for name, stats in report["cells"][cell].items()), flush=True)
    if book_dir and book_dir.exists():
        rows = load_book(book_dir)
        report["book"] = {"snapshots": len(rows)}
        for minutes in (5, 60):
            gross = book_returns(rows, minutes * 60 * 1000)
            values = np.array(gross, dtype=float)
            report["book"][f"{minutes}m"] = {
                "trades": int(len(values)),
                "avg_gross": float(values.mean()) if len(values) else None,
                "avg_after_taker": float(values.mean() - 2 * TAKER) if len(values) else None,
            }
        print("book", report["book"], flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Signal, fee and funding joins. No holdout.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--book", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from research.portfolio import parse_windows

    report = run(args.datadir, args.universe, parse_windows(args.windows), args.book)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
