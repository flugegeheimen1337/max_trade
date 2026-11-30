"""Binance aggressive flow and the Bybit cross-check. The holdout is not scored.

Bar taker-buy volume is the aggressor's size for that bar. It is not an order book.
Monthly aggTrades are used to check that sum and to describe large trades in three
pre-registered months. Those months cannot promote a candidate.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import HOLDOUT_START, TAKER, WINDOWS
from research.hysteresis import hac_t

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT")
AGG_MONTHS = ("2022-06", "2024-06", "2025-11")
LARGE_USD = {"BTCUSDT": 100_000.0, "ETHUSDT": 50_000.0, "SOLUSDT": 20_000.0}
ROUND_TRIP = 2 * TAKER
STRESS_ROUND = 2 * (TAKER + 0.0002)
HORIZONS = (("15m", 1), ("1h", 4), ("4h", 16), ("12h", 48), ("24h", 96))
PAST = 30 * 96
MIN_PAST = 500
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]


def _read_zip_csv(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            first = handle.readline().decode("utf-8", "replace")
            handle.seek(0)
            header = None if first[:1].isdigit() else 0
            frame = pd.read_csv(handle, header=header)
    if header is None:
        frame.columns = KLINE_COLUMNS[:frame.shape[1]]
    return frame


def load_klines(directory: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    frames = [_read_zip_csv(path) for path in sorted(directory.glob(f"{symbol}-{timeframe}-*.zip"))]
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates("open_time").sort_values("open_time")
    frame["date"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame = frame[frame["date"] < HOLDOUT_START]
    out = frame.set_index("date")[["open", "high", "low", "close", "volume", "taker_buy_volume"]].astype(float)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        return out
    freq = "15min" if timeframe == "15m" else "1h"
    grid = pd.date_range(out.index[0], out.index[-1], freq=freq, tz="UTC")
    return out.reindex(grid)


def load_bybit(datadir: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    base = symbol.removesuffix("USDT")
    path = datadir / "futures" / f"{base}_USDT_USDT-{timeframe}-futures.feather"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_feather(path).set_index("date").sort_index()
    frame = frame[frame.index < HOLDOUT_START]
    return frame[["open", "high", "low", "close"]].astype(float)


def load_funding(datadir: Path, symbol: str) -> pd.Series:
    base = symbol.removesuffix("USDT")
    path = datadir / "futures" / f"{base}_USDT_USDT-1h-funding_rate.feather"
    if not path.exists():
        return pd.Series(dtype=float)
    frame = pd.read_feather(path)
    frame = frame[frame["date"] < HOLDOUT_START]
    return frame.set_index("date")["funding_rate"].astype(float).sort_index()


def funding_per_bar(funding: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Funding whose timestamp falls in [bar open, next bar open)."""
    out = np.zeros(len(index), dtype=float)
    if funding.empty or len(index) == 0:
        return out
    stamps = funding.index.asi8
    values = funding.to_numpy(dtype=float)
    order = np.argsort(stamps, kind="mergesort")
    stamps = stamps[order]
    values = values[order]
    bar = index.asi8
    step = int(np.median(np.diff(bar))) if len(bar) > 1 else 0
    ends = np.append(bar[1:], bar[-1] + step)
    left = np.searchsorted(stamps, bar, side="left")
    right = np.searchsorted(stamps, ends, side="left")
    csum = np.concatenate([[0.0], np.cumsum(values)])
    return csum[right] - csum[left]


def _past_quantile(series: pd.Series, q: float) -> pd.Series:
    return series.rolling(PAST, min_periods=MIN_PAST).quantile(q).shift(1)


def _rules(frame: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Fourteen rules. The second array is +1 follow or -1 fade, already signed."""
    ret = frame["close"].pct_change()
    delta = 2 * frame["taker_buy_volume"] - frame["volume"]
    volume = frame["volume"]
    safe_volume = volume.replace(0, np.nan)
    imbalance = delta / safe_volume
    span = (frame["high"] - frame["low"]).replace(0, np.nan)
    close_pos = (frame["close"] - frame["low"]) / span
    scale = volume / volume.rolling(PAST, min_periods=MIN_PAST).median().shift(1)
    impact = ret.abs() / scale.replace(0, np.nan)
    delta_q = _past_quantile(delta.abs(), 0.99)
    vol_q = _past_quantile(volume, 0.99)
    vol_q95 = _past_quantile(volume, 0.95)
    med_abs = ret.abs().rolling(PAST, min_periods=MIN_PAST).median().shift(1)
    impact_q = _past_quantile(impact, 0.99)
    rules = []

    def add(name: str, mask: pd.Series, follow: np.ndarray) -> None:
        base = mask.fillna(False).to_numpy(dtype=bool) & np.isfinite(follow) & (follow != 0)
        rules.append((f"{name}_follow", base, follow))
        rules.append((f"{name}_fade", base, -follow))

    up = ((ret > 0.01) & (delta < 0)).fillna(False)
    down = ((ret < -0.01) & (delta > 0)).fillna(False)
    add("divergence_up", up, np.ones(len(frame)))
    add("divergence_down", down, -np.ones(len(frame)))
    absorb = delta.abs().ge(delta_q) & ret.abs().le(0.5 * med_abs)
    add("absorption", absorb, np.sign(delta.to_numpy()))
    imb = imbalance.abs().ge(0.6) & volume.ge(vol_q95)
    add("imbalance", imb, np.sign(imbalance.to_numpy()))
    active = volume.ge(vol_q) & ret.abs().gt(0)
    add("activity", active, np.sign(ret.to_numpy()))
    exhaust = delta.abs().ge(delta_q) & (((delta > 0) & close_pos.le(0.3)) | ((delta < 0) & close_pos.ge(0.7)))
    add("exhaustion", exhaust, np.sign(delta.to_numpy()))
    hit = impact.ge(impact_q)
    add("impact", hit, np.sign(ret.to_numpy()))
    return rules


def _trades(mask: np.ndarray, direction: np.ndarray, opens: np.ndarray, horizon: int,
            funding: np.ndarray, index: pd.DatetimeIndex) -> list[dict]:
    """Enter the next bar. The next signal may start when this one exits."""
    rows = []
    next_free = -1
    for i in np.flatnonzero(np.asarray(mask)):
        if i < next_free:
            continue
        entry = i + 1
        exit_at = entry + horizon
        if exit_at >= len(opens):
            continue
        sign = float(direction[i])
        if sign == 0 or not np.isfinite(sign):
            continue
        if not np.isfinite(opens[entry]) or not np.isfinite(opens[exit_at]) or opens[entry] <= 0:
            continue
        gross = sign * (opens[exit_at] / opens[entry] - 1)
        paid = float(funding[entry:exit_at].sum())
        rows.append({
            "time": index[i],
            "gross": float(gross),
            "net": float(gross - ROUND_TRIP - sign * paid),
            "stress": float(gross - STRESS_ROUND - sign * paid),
        })
        next_free = i + horizon
    return rows


def _summary(rows: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    chosen = sorted((row for row in rows if start <= row["time"] < end), key=lambda row: row["time"])
    if len(chosen) < 5:
        return {"n": len(chosen), "status": "THIN"}
    gross = np.array([row["gross"] for row in chosen])
    net = np.array([row["net"] for row in chosen])
    stress = np.array([row["stress"] for row in chosen])
    return {
        "n": int(len(chosen)),
        "mean_gross": float(gross.mean()),
        "mean_net": float(net.mean()),
        "mean_stress": float(stress.mean()),
        "hac_t": hac_t(net),
        "gross_hac_t": hac_t(gross),
    }


def _passes(summary: dict, t_min: float) -> bool:
    dev = summary.get("development") or {}
    val = summary.get("validation") or {}
    return bool(
        dev.get("n", 0) >= 30 and val.get("n", 0) >= 30
        and dev.get("mean_net", 0) > 0 and val.get("mean_net", 0) > 0
        and (dev.get("hac_t") or 0) >= t_min and (val.get("hac_t") or 0) >= t_min
        and dev.get("mean_stress", 0) > 0 and val.get("mean_stress", 0) > 0
    )


def _windowed(rows: list[dict], t_min: float, reachable: bool = True) -> dict:
    cell = {label: _summary(rows, *span) for label, span in WINDOWS.items()}
    cell["passed"] = bool(reachable and _passes(cell, t_min))
    cell["reachable"] = reachable
    counts: dict[str, int] = {}
    for row in rows:
        if WINDOWS["development"][0] <= row["time"] < WINDOWS["development"][1]:
            counts[row.get("symbol", "")] = counts.get(row.get("symbol", ""), 0) + 1
    cell["development_by_symbol"] = counts
    return cell


def _forward(opens: pd.Series) -> pd.Series:
    """Return from the next bar's open to the open after that."""
    return opens.shift(-2) / opens.shift(-1) - 1


def cross_trades(binance: pd.DataFrame, bybit: pd.DataFrame, funding: pd.Series, freq: str,
                 symbol: str) -> dict[str, list[dict]]:
    """One-bar holds do not overlap, so every bar with a known next-bar price is eligible."""
    if binance.empty or bybit.empty:
        return {}
    start = max(binance.index[0], bybit.index[0])
    end = min(binance.index[-1], bybit.index[-1])
    if end <= start:
        return {}
    grid = pd.date_range(start, end, freq=freq, tz="UTC")
    left = binance.reindex(grid)
    right = bybit.reindex(grid)
    premium = left["close"] / right["close"] - 1
    past = 30 * 24 if freq == "1h" else 30 * 96
    hi = premium.rolling(past, min_periods=max(50, past // 4)).quantile(0.95).shift(1)
    lo = premium.rolling(past, min_periods=max(50, past // 4)).quantile(0.05).shift(1)
    bn_ret = left["close"].pct_change()
    imbalance = (2 * left["taker_buy_volume"] - left["volume"]) / left["volume"].replace(0, np.nan)
    fwd = _forward(right["open"])
    same = right["open"].shift(-1) / right["open"] - 1
    fund = pd.Series(funding_per_bar(funding, grid), index=grid).shift(-1).fillna(0.0)
    specs = {
        "premium": ((premium > hi).astype(float) - (premium < lo).astype(float), fwd),
        "lead": (np.sign(bn_ret).where(bn_ret.abs() > 0.003, 0.0), fwd),
        "flow": (np.sign(imbalance).where(imbalance.abs() > 0.3, 0.0), fwd),
        "lead_same_bar": (np.sign(bn_ret).where(bn_ret.abs() > 0.003, 0.0), same),
    }
    out: dict[str, list[dict]] = {}
    for name, (signal, ret) in specs.items():
        sign = pd.Series(signal, index=grid).fillna(0.0)
        price_ret = pd.Series(ret, index=grid)
        take = sign.ne(0) & price_ret.notna()
        gross = sign[take] * price_ret[take]
        paid = sign[take] * fund[take]
        rows = []
        for stamp, value, cost in zip(gross.index, gross.to_numpy(), paid.to_numpy()):
            rows.append({
                "time": stamp,
                "symbol": symbol,
                "gross": float(value),
                "net": float(value - ROUND_TRIP - cost),
                "stress": float(value - STRESS_ROUND - cost),
            })
        out[name] = rows
    return out


def _maker_flag(value) -> bool:
    """True means the buyer was the maker, so the seller was the aggressor."""
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _scan_agg(path: Path, minimum: float) -> dict:
    buys: dict[int, float] = {}
    large_buy: dict[int, float] = {}
    large_sell: dict[int, float] = {}
    rows = 0
    duplicate_ids = 0
    backward = 0
    last_id = None
    last_stamp = None
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            first = handle.readline()
            handle.seek(0)
            header = None if first[:1].isdigit() else 0
            usecols = [0, 1, 2, 5, 6] if header is None else [
                "agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker",
            ]
            reader = pd.read_csv(handle, header=header, usecols=usecols, chunksize=2_000_000)
            for chunk in reader:
                if header is None:
                    chunk.columns = ["agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker"]
                ids = chunk["agg_trade_id"].to_numpy()
                duplicate_ids += int(pd.Series(ids).duplicated().sum())
                if last_id is not None:
                    duplicate_ids += int((ids <= last_id).sum())
                last_id = ids[-1]
                price = chunk["price"].to_numpy(dtype=float)
                qty = chunk["quantity"].to_numpy(dtype=float)
                stamp = chunk["transact_time"].to_numpy(dtype=np.int64)
                raw = chunk["is_buyer_maker"]
                if raw.dtype == object or str(raw.dtype) == "string":
                    maker = raw.astype(str).str.strip().str.lower().eq("true").to_numpy()
                else:
                    maker = raw.to_numpy(dtype=bool)
                rows += len(chunk)
                backward += int((np.diff(stamp) < 0).sum())
                if last_stamp is not None and stamp[0] < last_stamp:
                    backward += 1
                last_stamp = int(stamp[-1])
                hour = (stamp // 3_600_000) * 3_600_000
                buy = ~maker
                _add_grouped(buys, hour[buy], qty[buy])
                notional = price * qty
                big = notional >= minimum
                _add_grouped(large_buy, hour[big & buy], notional[big & buy])
                _add_grouped(large_sell, hour[big & ~buy], notional[big & ~buy])
    return {
        "rows": rows,
        "backward_steps": backward,
        "duplicate_ids": duplicate_ids,
        "buys": buys,
        "large_buy": large_buy,
        "large_sell": large_sell,
    }


def _add_grouped(bucket: dict[int, float], hour: np.ndarray, values: np.ndarray) -> None:
    if len(values) == 0:
        return
    for key, value in pd.Series(values).groupby(hour).sum().items():
        bucket[int(key)] = bucket.get(int(key), 0.0) + float(value)


def agg_check(directory: Path, klines: dict[str, pd.DataFrame]) -> dict:
    """Hourly aggressive-buy sum against the kline, plus a descriptive large-trade note."""
    out = {"months": {}, "candidate": False, "large_trade": {"candidate": False, "symbols": {}}}
    descriptive: dict[str, list[float]] = {}
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        descriptive[symbol] = []
        for month in AGG_MONTHS:
            path = directory / f"{symbol}-aggTrades-{month}.zip"
            key = f"{symbol}-{month}"
            if not path.exists() or path.stat().st_size < 1_000_000:
                out["months"][key] = {"status": "MISSING"}
                continue
            print("agg", key, flush=True)
            scanned = _scan_agg(path, LARGE_USD[symbol])
            hourly = klines.get(symbol)
            left = pd.Series(scanned["buys"], dtype=float)
            left.index = pd.to_datetime(left.index, unit="ms", utc=True)
            record = {
                "rows": scanned["rows"],
                "backward_steps": scanned["backward_steps"],
                "large_buy_usd": float(sum(scanned["large_buy"].values())),
                "large_sell_usd": float(sum(scanned["large_sell"].values())),
            }
            if hourly is None or hourly.empty:
                record["status"] = "NO_KLINE"
            else:
                both = pd.concat([left.rename("agg"), hourly["taker_buy_volume"].rename("kline")], axis=1, join="inner")
                both = both.replace(0, np.nan).dropna()
                error = (both["agg"] - both["kline"]).abs() / both["kline"]
                record["hours"] = int(len(both))
                record["median_abs_pct_vs_kline"] = None if error.empty else float(error.median())
                record["p95_abs_pct_vs_kline"] = None if error.empty else float(error.quantile(0.95))
                close = hourly["close"].dropna()
                nxt = close.shift(-1) / close - 1
                buy_usd = pd.Series(scanned["large_buy"], dtype=float)
                sell_usd = pd.Series(scanned["large_sell"], dtype=float)
                buy_usd.index = pd.to_datetime(buy_usd.index, unit="ms", utc=True)
                sell_usd.index = pd.to_datetime(sell_usd.index, unit="ms", utc=True)
                flow = buy_usd.sub(sell_usd, fill_value=0.0)
                dominant = flow[flow > 0]
                moved = nxt.reindex(dominant.index).dropna()
                record["large_buy_dominant_hours"] = int(len(moved))
                record["mean_next_hour_when_large_buy_dominates"] = None if moved.empty else float(moved.mean())
                descriptive[symbol].extend(float(value) for value in moved.tolist())
            out["months"][key] = record
        values = np.array(descriptive[symbol], dtype=float)
        out["large_trade"]["symbols"][symbol] = {
            "n": int(len(values)),
            "mean_next_hour": None if len(values) == 0 else float(values.mean()),
            "candidate": False,
        }
    return out


def run(binance: Path, bybit: Path, bybit_15m: Path, funding_dir: Path) -> dict:
    kline_dir = binance / "klines"
    report: dict = {
        "holdout_loaded": False,
        "symbols": {},
        "events": {},
        "cross": {},
        "any_event_passed": False,
        "any_cross_passed": False,
    }
    pooled: dict[tuple[str, str], list[dict]] = {}
    hourly: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        bars = load_klines(kline_dir, symbol, "15m")
        hourly[symbol] = load_klines(kline_dir, symbol, "1h")
        funding = load_funding(funding_dir, symbol)
        report["symbols"][symbol] = {
            "bars_15m": int(bars["close"].notna().sum()) if not bars.empty else 0,
            "missing_15m": int(bars["close"].isna().sum()) if not bars.empty else None,
            "first": None if bars.empty else str(bars.index[0]),
            "last": None if bars.empty else str(bars.index[-1]),
            "funding_points": int(len(funding)),
        }
        if bars.empty:
            continue
        print(symbol, int(bars["close"].notna().sum()), flush=True)
        fund = funding_per_bar(funding, bars.index)
        opens = bars["open"].to_numpy(dtype=float)
        for name, mask, direction in _rules(bars):
            for horizon, width in HORIZONS:
                trades = _trades(mask, direction, opens, width, fund, bars.index)
                for row in trades:
                    row["symbol"] = symbol
                pooled.setdefault((name, horizon), []).extend(trades)
    for (name, horizon), rows in pooled.items():
        report["events"][f"{name}|{horizon}"] = _windowed(rows, 3.5)
    report["any_event_passed"] = any(cell["passed"] for cell in report["events"].values())
    for timeframe, root, freq in (("1h", bybit, "1h"), ("15m", bybit_15m, "15min")):
        grouped: dict[str, list[dict]] = {}
        coverage = {}
        for symbol in SYMBOLS:
            left = hourly[symbol] if timeframe == "1h" else load_klines(kline_dir, symbol, "15m")
            right = load_bybit(root, symbol, "1h" if timeframe == "1h" else "15m")
            trades = cross_trades(left, right, load_funding(funding_dir, symbol), freq, symbol)
            both = 0 if left.empty or right.empty else int(len(left.index.intersection(right.index)))
            coverage[symbol] = {"bybit_bars": int(len(right)), "shared_timestamps": both}
            for name, rows in trades.items():
                grouped.setdefault(name, []).extend(rows)
            print("cross", timeframe, symbol, both, flush=True)
        report["cross"][timeframe] = {
            "coverage": coverage,
            "cells": {
                name: _windowed(rows, 3.0, reachable=name != "lead_same_bar")
                for name, rows in grouped.items()
            },
        }
    report["any_cross_passed"] = any(
        cell["passed"]
        for timeframe in report["cross"].values()
        for cell in timeframe["cells"].values()
    )
    report["agg"] = agg_check(binance / "aggtrades", hourly)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Flow and cross-exchange study. No holdout.")
    parser.add_argument("--binance", type=Path, required=True)
    parser.add_argument("--bybit", type=Path, required=True)
    parser.add_argument("--bybit-15m", type=Path, required=True)
    parser.add_argument("--funding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.binance, args.bybit, args.bybit_15m, args.funding)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print("events_passed", report["any_event_passed"], "cross_passed", report["any_cross_passed"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
