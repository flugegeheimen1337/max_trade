"""One pre-registered replication of the iteration-21 24h down-fade.

The Binance cell is recomputed first. If it misses the published trade count or
mean, the run stops. Bybit and OKX use the same mask, horizon and costs.
The holdout is not scored. A pass on the same calendar is not a candidate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import HOLDOUT_START, WINDOWS
from research.flow import (
    ROUND_TRIP,
    STRESS_ROUND,
    _passes,
    _rules,
    _summary,
    _trades,
    funding_per_bar,
    load_funding,
    load_klines,
)
from research.hysteresis import hac_t

PUBLISHED_DEV_N = 165
PUBLISHED_DEV_NET = 0.014744463069102747
HORIZON = 96
DROP = {"DOGEUSDT", "XRPUSDT", "SOLUSDT"}
BOOT_SEED = 22
BOOT_REPS = 1000


def load_bars(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size < 10:
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        return pd.DataFrame()
    frame["date"] = pd.to_datetime(frame["date_ms"], unit="ms", utc=True)
    frame = frame[frame["date"] < HOLDOUT_START]
    out = frame.set_index("date")[["open", "high", "low", "close", "volume", "taker_buy"]].astype(float)
    out = out.rename(columns={"taker_buy": "taker_buy_volume"})
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        return out
    grid = pd.date_range(out.index[0], out.index[-1], freq="15min", tz="UTC")
    return out.reindex(grid)


def down_fade(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ret = frame["close"].pct_change()
    delta = 2 * frame["taker_buy_volume"] - frame["volume"]
    mask = ((ret < -0.01) & (delta > 0)).fillna(False).to_numpy(dtype=bool)
    return mask, np.ones(len(frame))


def collect(frame: pd.DataFrame, funding: pd.Series, symbol: str) -> list[dict]:
    if frame.empty:
        return []
    mask, direction = down_fade(frame)
    fund = funding_per_bar(funding, frame.index)
    rows = _trades(mask, direction, frame["open"].to_numpy(dtype=float), HORIZON, fund, frame.index)
    for row in rows:
        row["symbol"] = symbol
    return rows


def block_ci(values: np.ndarray, seed: int = BOOT_SEED, reps: int = BOOT_REPS) -> dict | None:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    block = max(1, int(np.floor(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nblocks))
    offset = np.arange(block)
    index = (starts[..., None] + offset) % n
    means = x[index].reshape(reps, -1)[:, :n].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"low": float(low), "high": float(high), "block": block, "includes_zero": bool(low <= 0 <= high)}


def _window_rows(rows: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    return sorted((row for row in rows if start <= row["time"] < end), key=lambda row: row["time"])


def diagnostics(rows: list[dict], btc: pd.Series) -> dict:
    report = {}
    for name, span in WINDOWS.items():
        chosen = _window_rows(rows, *span)
        nets = np.array([row["net"] for row in chosen], dtype=float)
        by: dict[str, list[float]] = {}
        for row in chosen:
            by.setdefault(row["symbol"], []).append(row["net"])
        positive = sum(value for value in nets if value > 0)
        shares = {symbol: (sum(v for v in values if v > 0) / positive if positive else None)
                  for symbol, values in by.items()}
        without = [row for row in chosen if row["symbol"] not in DROP]
        trimmed = sorted(chosen, key=lambda row: row["net"])[:-5] if len(chosen) > 5 else []
        vol = btc.pct_change().rolling(30 * 96).std()
        vol_cut = vol.rolling(365 * 96, min_periods=30 * 96).median().shift(1)
        trend = btc.pct_change(30 * 96)
        regimes = {"up": [], "down": [], "high_vol": [], "low_vol": []}
        for row in chosen:
            stamp = row["time"]
            move = trend.asof(stamp) if not trend.empty else np.nan
            scale = vol.asof(stamp) if not vol.empty else np.nan
            cutoff = vol_cut.asof(stamp) if not vol_cut.empty else np.nan
            if pd.notna(move):
                regimes["up" if move > 0 else "down"].append(row["net"])
            if pd.notna(scale) and pd.notna(cutoff):
                regimes["high_vol" if scale > cutoff else "low_vol"].append(row["net"])
        report[name] = {
            "n": len(chosen),
            "by_symbol": {symbol: {"n": len(values), "mean_net": float(np.mean(values))} for symbol, values in by.items()},
            "positive_share": shares,
            "without_doge_xrp_sol": _mean(without),
            "without_five_winners": _mean(trimmed),
            "bootstrap": None if len(nets) < 10 else block_ci(nets),
            "regimes": {key: _mean_values(values) for key, values in regimes.items()},
        }
    return report


def _mean(rows: list[dict]) -> dict:
    if len(rows) < 5:
        return {"n": len(rows), "status": "THIN"}
    nets = np.array([row["net"] for row in rows], dtype=float)
    return {"n": len(rows), "mean_net": float(nets.mean()), "hac_t": hac_t(nets)}


def _mean_values(values: list[float]) -> dict:
    if len(values) < 5:
        return {"n": len(values), "status": "THIN"}
    return {"n": len(values), "mean_net": float(np.mean(values))}


def portfolio(rows: list[dict], frames: dict[str, pd.DataFrame], funding: dict[str, pd.Series]) -> dict:
    """Each symbol uses one sixth of capital. Overlapping names share the account, they do not each take all of it."""
    if not frames:
        return {"status": "DATA_UNAVAILABLE"}
    index = pd.DatetimeIndex(sorted(set().union(*[frame.index for frame in frames.values()])))
    index = index[index < HOLDOUT_START]
    ret = pd.Series(0.0, index=index)
    cost = pd.Series(0.0, index=index)
    held = pd.Series(0.0, index=index)
    weight = 1.0 / 6.0
    for row in rows:
        frame = frames[row["symbol"]]
        entry = frame.index.searchsorted(row["time"]) + 1
        exit_at = entry + HORIZON
        if exit_at >= len(frame.index):
            continue
        stamps = frame.index[entry:exit_at]
        opens = frame["open"].to_numpy(dtype=float)
        step = pd.Series(opens, index=frame.index).pct_change().shift(-1)
        fund = pd.Series(funding_per_bar(funding[row["symbol"]], frame.index), index=frame.index)
        ret.loc[stamps] = ret.loc[stamps] + weight * step.reindex(stamps).fillna(0.0)
        cost.loc[frame.index[entry]] = cost.loc[frame.index[entry]] + weight * (ROUND_TRIP / 2)
        cost.loc[frame.index[exit_at - 1]] = cost.loc[frame.index[exit_at - 1]] + weight * (ROUND_TRIP / 2)
        ret.loc[stamps] = ret.loc[stamps] - weight * fund.reindex(stamps).fillna(0.0)
        held.loc[stamps] = held.loc[stamps] + 1
    net = ret - cost
    out = {"max_concurrent": int(held.max()) if len(held) else 0}
    for name, span in WINDOWS.items():
        part = net[(net.index >= span[0]) & (net.index < span[1])]
        out[name] = {
            "bars": int(len(part)),
            "return": float(part.sum()),
            "hac_t": hac_t(part.to_numpy()),
            "mean_concurrent": float(held.reindex(part.index).mean()) if len(part) else None,
        }
    return out


def _overlap(rows: list[dict]) -> dict:
    intervals = []
    for row in rows:
        start = pd.Timestamp(row["time"])
        intervals.append((start + pd.Timedelta(minutes=15), start + pd.Timedelta(minutes=15 * (HORIZON + 1)), row["symbol"]))
    intervals.sort()
    overlapping = 0
    for i, (start, end, symbol) in enumerate(intervals):
        for other_start, other_end, other_symbol in intervals[i + 1:]:
            if other_start >= end:
                break
            if other_symbol != symbol and other_start < end and start < other_end:
                overlapping += 1
                break
    return {"trades": len(rows), "trades_overlapping_another_symbol": overlapping}


def _fails(diag: dict, book: dict) -> dict:
    flags = {}
    for name in ("development", "validation"):
        kept = diag[name]["without_doge_xrp_sol"]
        flags[f"alts_{name}"] = kept.get("mean_net", 0) <= 0 or kept.get("status") == "THIN"
        trimmed = diag[name]["without_five_winners"]
        flags[f"extremes_{name}"] = trimmed.get("mean_net", 0) <= 0 or trimmed.get("status") == "THIN"
        boot = diag[name]["bootstrap"]
        flags[f"bootstrap_{name}"] = True if boot is None else bool(boot["includes_zero"])
        flags[f"portfolio_{name}"] = book.get(name, {}).get("return", 0) <= 0
    shares = diag["development"]["positive_share"]
    top = max(shares, key=lambda symbol: shares[symbol] or 0) if shares else None
    top_share = (shares.get(top) or 0) if top else 0
    without_top = [row for row in _window_rows([], *WINDOWS["development"])]
    flags["concentration"] = bool(top_share > 0.5)
    flags["top_symbol"] = top
    flags["top_share"] = top_share
    return flags


def evaluate(rows: list[dict], frames: dict[str, pd.DataFrame], funding: dict[str, pd.Series],
             btc: pd.Series, funding_complete: bool) -> dict:
    cell = {label: _summary(rows, *span) for label, span in WINDOWS.items()}
    primary = bool(funding_complete and _passes(cell, 3.5))
    diag = diagnostics(rows, btc)
    book = portfolio(rows, frames, funding)
    flags = _fails(diag, book)
    # Concentration closes the direction only together with a non-positive mean after the name is removed.
    if flags["top_symbol"]:
        kept = [row for row in _window_rows(rows, *WINDOWS["development"]) if row["symbol"] != flags["top_symbol"]]
        flags["concentration"] = bool(flags["top_share"] > 0.5 and (not kept or float(np.mean([row["net"] for row in kept])) <= 0))
    closed = (not primary) or any(flags[key] for key in flags if key.endswith(("development", "validation")) or key == "concentration")
    return {
        "cell": cell,
        "primary_pass": primary,
        "funding_complete": funding_complete,
        "diagnostics": diag,
        "portfolio": book,
        "overlap": _overlap(rows),
        "flags": flags,
        "closed": closed,
        "candidate": False,
    }


def reproduce_binance(kline_dir: Path, funding_dir: Path) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    frames = {}
    rows = []
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"):
        frame = load_klines(kline_dir, symbol, "15m")
        own = collect(frame, load_funding(funding_dir, symbol), symbol)
        reference = {name: (mask, direction) for name, mask, direction in _rules(frame)}
        mask, direction = reference["divergence_down_fade"]
        fund = funding_per_bar(load_funding(funding_dir, symbol), frame.index)
        check = _trades(mask, direction, frame["open"].to_numpy(dtype=float), HORIZON, fund, frame.index)
        if len(check) != len(own):
            raise SystemExit(f"{symbol} mask drifted from the iteration-21 rule: {len(own)} != {len(check)}")
        frames[symbol] = frame
        rows.extend(own)
    summary = _summary(rows, *WINDOWS["development"])
    if summary.get("n") != PUBLISHED_DEV_N or abs(summary.get("mean_net", 0) - PUBLISHED_DEV_NET) > 0.0001:
        raise SystemExit(f"Binance cell did not reproduce: {summary}")
    return rows, frames


def run(binance: Path, flow_dir: Path, funding_dir: Path) -> dict:
    binance_rows, binance_frames = reproduce_binance(binance / "klines", funding_dir)
    btc = binance_frames["BTCUSDT"]["close"]
    report = {
        "holdout_loaded": False,
        "candidate": False,
        "binance_reproduction": _summary(binance_rows, *WINDOWS["development"]),
        "venues": {},
    }
    for venue, complete in (("bybit", True), ("okx", False)):
        frames = {}
        funding = {}
        rows = []
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"):
            frame = load_bars(flow_dir / f"{venue}-{symbol}.csv")
            fund = load_funding(funding_dir, symbol) if venue == "bybit" else pd.Series(dtype=float)
            frames[symbol] = frame
            funding[symbol] = fund
            rows.extend(collect(frame, fund, symbol))
            print(venue, symbol, len(frame), flush=True)
        price = frames["BTCUSDT"]["close"] if not frames["BTCUSDT"].empty else btc
        report["venues"][venue] = evaluate(rows, frames, funding, price, complete)
        report["venues"][venue]["bars"] = {symbol: int(frame["close"].notna().sum()) for symbol, frame in frames.items()}
    bybit = report["venues"]["bybit"]
    report["direction_closed"] = bool(bybit["closed"])
    report["research_paused"] = True
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replicate one flow event. No holdout.")
    parser.add_argument("--binance", type=Path, required=True)
    parser.add_argument("--flow", type=Path, required=True)
    parser.add_argument("--funding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.binance, args.flow, args.funding)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"closed": report["direction_closed"], "bybit_pass": report["venues"]["bybit"]["primary_pass"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
