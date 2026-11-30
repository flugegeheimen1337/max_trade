"""Iteration 20. New mechanisms only. The holdout is not loaded.

Rules are fixed in docs/futures-iteration-20-protocol.md. Paper strategies are
not imported. A passing cell stays inside development and validation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TAKER = 0.00055
MAKER = 0.0002
STRESS = 0.001
PENETRATION = 0.0001
HOLDOUT_START = pd.Timestamp("2026-02-15", tz="UTC")
WINDOWS = {
    "early": (pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC")),
    "development": (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2025-05-06", tz="UTC")),
    "validation": (pd.Timestamp("2025-05-06", tz="UTC"), HOLDOUT_START),
}
HORIZONS = (
    ("1h", "1h", 24 * 365),
    ("4h", "4h", 6 * 365),
    ("12h", "12h", 2 * 365),
    ("24h", "1D", 365),
)


def _stem(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_")


def quintile_weights(score: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Long the top fifth and short the bottom fifth. Empty when fewer than 10 names."""
    ranked = score.where(eligible)
    count = ranked.notna().sum(axis=1)
    k = (count // 5).where(count >= 10)
    order = ranked.rank(axis=1, method="first", ascending=True)
    long = order.sub(count - k, axis=0).gt(0) & ranked.notna()
    short = order.le(k, axis=0) & ranked.notna()
    signed = long.astype(float) - short.astype(float)
    return signed.div(k, axis=0).mul(0.5).fillna(0.0)


def turn_amounts(prev: pd.DataFrame, held: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Size opened and size closed. A flip closes the old side and opens the new one."""
    prev_sign = np.sign(prev.to_numpy())
    held_sign = np.sign(held.to_numpy())
    same = (prev_sign * held_sign) >= 0
    prev_abs = np.abs(prev.to_numpy())
    held_abs = np.abs(held.to_numpy())
    closed = np.where(same, np.maximum(0.0, prev_abs - held_abs), prev_abs)
    opened = np.where(same, np.maximum(0.0, held_abs - prev_abs), held_abs)
    return (
        pd.DataFrame(opened, index=held.index, columns=held.columns),
        pd.DataFrame(closed, index=held.index, columns=held.columns),
    )


def book_frame(weights: pd.DataFrame, close: pd.DataFrame, funding: pd.DataFrame,
               entry_fee: float, exit_fee: float) -> pd.DataFrame:
    held = weights.shift(1).fillna(0.0)
    prev = held.shift(1).fillna(0.0)
    price = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund = funding.reindex(index=close.index, columns=close.columns).fillna(0.0)
    contribution = held * (price - fund)
    opened, closed = turn_amounts(prev, held)
    entry_turnover = opened.sum(axis=1)
    exit_turnover = closed.sum(axis=1)
    frame = pd.DataFrame({
        "gross": contribution.sum(axis=1),
        "cost": entry_turnover * entry_fee + exit_turnover * exit_fee,
        "turnover": entry_turnover + exit_turnover,
    }, index=close.index)
    return frame.join(contribution.add_prefix("c:"))


def penetrate(weights: pd.DataFrame, close: pd.DataFrame, low: pd.DataFrame, high: pd.DataFrame,
              gap: float = PENETRATION) -> pd.DataFrame:
    """Keep a weight only when the next bar trades at least `gap` through the close."""
    limit = close
    long_ok = low.shift(-1).le(limit * (1 - gap))
    short_ok = high.shift(-1).ge(limit * (1 + gap))
    keep = ((weights > 0) & long_ok) | ((weights < 0) & short_ok)
    return weights.where(keep, 0.0)


def hold_after(signal: pd.DataFrame, bars: int) -> pd.DataFrame:
    values = signal.fillna(False).to_numpy(dtype=bool)
    out = np.zeros(values.shape, dtype=float)
    for col in range(values.shape[1]):
        column = values[:, col]
        i = 0
        while i < len(column):
            if column[i]:
                stop = min(len(column), i + bars)
                out[i:stop, col] = 1.0
                i = stop
            else:
                i += 1
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    gross = raw.abs().sum(axis=1)
    return raw.div(gross.where(gross > 0), axis=0).fillna(0.0)


def eligible_mask(index: pd.DatetimeIndex, columns: pd.Index, months: dict[str, list[str]],
                  bar: pd.Timedelta) -> pd.DataFrame:
    held = pd.Series(index + bar, index=index).dt.strftime("%Y-%m")
    mask = pd.DataFrame(False, index=index, columns=columns)
    for month, rows in held.groupby(held):
        members = [pair for pair in months.get(str(month), []) if pair in mask.columns]
        if members:
            mask.loc[rows.index, members] = True
    return mask


def residual_weights(close: pd.DataFrame, eligible: pd.DataFrame, window: int = 30,
                     z_entry: float = 2.0) -> pd.DataFrame:
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    btc_name = "BTC/USDT:USDT"
    btc = ret[btc_name]
    var = btc.rolling(window).var().shift(1)
    raw = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    betas = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for col in close.columns:
        if col == btc_name:
            continue
        beta = ret[col].rolling(window).cov(btc).shift(1) / var
        betas[col] = beta.replace([np.inf, -np.inf], np.nan)
        resid = ret[col] - betas[col] * btc
        score = resid / resid.rolling(window).std().shift(1)
        long = (score < -z_entry) & eligible[col]
        short = (score > z_entry) & eligible[col]
        raw[col] = np.where(long, 1.0, np.where(short, -1.0, 0.0))
    hedge = -(raw.drop(columns=[btc_name], errors="ignore") * betas.drop(columns=[btc_name], errors="ignore")).sum(axis=1)
    raw[btc_name] = hedge.fillna(0.0)
    return normalise(raw)


def oi_weights(close: pd.DataFrame, oi: pd.DataFrame, eligible: pd.DataFrame, move: float = 0.01) -> pd.DataFrame:
    ret = close.pct_change()
    oi_ret = oi.reindex(index=close.index, columns=close.columns).pct_change()
    known = eligible & oi_ret.notna() & ret.notna()
    long = (ret < -move) & (oi_ret < 0) & known
    short = (ret > move) & (oi_ret < 0) & known
    return normalise(long.astype(float) - short.astype(float))


def expansion_signals(close: pd.DataFrame, eligible: pd.DataFrame, lookback: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    ret = close.pct_change()
    prior_high = close.rolling(lookback).max().shift(1)
    prior_low = close.rolling(lookback).min().shift(1)
    expand = ret.rolling(5).std() > ret.rolling(lookback).std()
    long_sig = (close > prior_high) & expand & eligible
    short_sig = (close < prior_low) & expand & eligible
    both = long_sig & short_sig
    return long_sig & ~both, short_sig & ~both


def train_rows(index: pd.DatetimeIndex, month_start: pd.Timestamp) -> np.ndarray:
    """A row's label is the next bar, so it is known only when that bar is before the month."""
    nxt = pd.Series(index, index=index).shift(-1)
    return (nxt < month_start).fillna(False).to_numpy()


def ml_filter(weights: pd.DataFrame, features: list[pd.DataFrame], nxt_return: pd.DataFrame,
              min_months: int = 6, min_rows: int = 500) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression

    index = weights.index
    first_month = index.min() + pd.DateOffset(months=min_months)
    filtered = weights.copy()
    months = pd.Index(index.tz_convert("UTC").strftime("%Y-%m"))
    matrix = np.column_stack([
        feature.reindex(index=index, columns=weights.columns).to_numpy(dtype=float).ravel()
        for feature in features
    ])
    label = nxt_return.reindex(index=index, columns=weights.columns).to_numpy(dtype=float).ravel()
    width = len(weights.columns)
    for period in months.unique():
        month_start = pd.Timestamp(f"{period}-01", tz="UTC")
        in_month = np.asarray(months == period)
        if month_start < first_month:
            filtered.iloc[in_month] = 0.0
            continue
        safe = np.repeat(train_rows(index, month_start), width)
        usable = safe & np.isfinite(matrix).all(axis=1) & np.isfinite(label)
        y = (label[usable] > 0).astype(int)
        if int(usable.sum()) < min_rows or len(np.unique(y)) < 2:
            filtered.iloc[in_month] = 0.0
            continue
        train = matrix[usable]
        center = train.mean(axis=0)
        spread = train.std(axis=0)
        spread[spread == 0] = 1.0
        model = LogisticRegression(C=1.0, max_iter=400)
        model.fit((train - center) / spread, y)
        pred_ok = np.repeat(in_month, width) & np.isfinite(matrix).all(axis=1)
        probability = np.full(matrix.shape[0], np.nan)
        if pred_ok.any():
            probability[pred_ok] = model.predict_proba((matrix[pred_ok] - center) / spread)[:, 1]
        prob = pd.DataFrame(probability.reshape(len(index), width), index=index, columns=weights.columns)
        keep = ((weights > 0) & (prob >= 0.5)) | ((weights < 0) & (prob <= 0.5))
        filtered.iloc[in_month] = normalise(weights.where(keep, 0.0)).iloc[in_month].to_numpy()
    return filtered


def _window_metrics(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, periods: int) -> dict:
    window = frame[(frame.index >= start) & (frame.index < end)]
    if window.empty or len(window) < 2:
        return {"status": "DATA_UNAVAILABLE"}
    net = window["gross"] - window["cost"]
    std = float(net.std(ddof=1))
    curve = net.cumsum()
    contributions = window.filter(like="c:").sum()
    profit = float(contributions[contributions > 0].sum())
    turnover = float(window["turnover"].sum())
    gross_series = window["gross"]
    gross = float(gross_series.sum())
    gross_std = float(gross_series.std(ddof=1))
    step = 1.0 + net.to_numpy()
    ruined = np.flatnonzero(step <= 0)
    if len(ruined):
        step[ruined[0]:] = 0.0
    equity = float(np.prod(step) - 1)
    share = None if profit <= 0 else float(contributions.max() / profit)
    return {
        "bars": int(len(net)),
        "return": float(net.sum()),
        "return_gross": gross,
        "cost": float(window["cost"].sum()),
        "sharpe": float(net.mean() / std * math.sqrt(periods)) if std > 0 else 0.0,
        "t": float(net.mean() / (std / math.sqrt(len(net)))) if std > 0 else 0.0,
        "max_drawdown": float((curve - curve.cummax()).min()),
        "compounded": equity,
        "turnover_per_bar": float(window["turnover"].mean()),
        "breakeven_fee": (gross / turnover) if turnover > 0 else None,
        "gross_sharpe": float(gross_series.mean() / gross_std * math.sqrt(periods)) if gross_std > 0 else 0.0,
        "gross_t": float(gross_series.mean() / (gross_std / math.sqrt(len(gross_series)))) if gross_std > 0 else 0.0,
        "top_coin_share": share,
        "top_coin": None if profit <= 0 else contributions.idxmax().removeprefix("c:"),
        "stress_return": float((window["gross"] - window["turnover"] * STRESS).sum()),
    }


def pack(frame: pd.DataFrame, periods: int, role: str) -> dict:
    if frame.index.max() >= HOLDOUT_START:
        raise SystemExit("holdout bar reached the book")
    windows = {name: _window_metrics(frame, *span, periods) for name, span in WINDOWS.items()}
    checks = {}
    for name in WINDOWS:
        metrics = windows[name]
        checks[name] = bool(metrics.get("return", 0) > 0 and metrics.get("sharpe", 0) >= 0.5)
    dev = windows["development"]
    share = dev.get("top_coin_share")
    checks["development_stress"] = bool(dev.get("stress_return", 0) > 0)
    checks["development_top_coin_le_50"] = share is not None and share <= 0.5
    passed = all(checks.values()) if role == "hypothesis" else False
    return {"role": role, "passed": passed, "checks": checks, "windows": windows}


def scale_down(frame: pd.DataFrame, target: float = 0.10, lookback: int = 30) -> pd.DataFrame:
    net = frame["gross"] - frame["cost"]
    vol = net.rolling(lookback).std().shift(1) * math.sqrt(365)
    scale = (target / vol).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).fillna(0.0)
    scaled = frame.copy()
    scaled["gross"] = frame["gross"] * scale
    scaled["cost"] = frame["cost"] * scale
    scaled["turnover"] = frame["turnover"] * scale
    for column in frame.filter(like="c:"):
        scaled[column] = frame[column] * scale
    return scaled


def adverse_selection(weights: pd.DataFrame, filled: pd.DataFrame, close: pd.DataFrame) -> dict:
    nxt = close.pct_change().shift(-1)

    def side(mask: pd.DataFrame) -> dict:
        values = nxt.where(mask).stack()
        values = values[np.isfinite(values)]
        return {"n": int(len(values)), "mean": None if values.empty else float(values.mean())}

    return {
        "long_filled": side((weights > 0) & (filled != 0)),
        "long_missed": side((weights > 0) & (filled == 0)),
        "short_filled": side((weights < 0) & (filled != 0)),
        "short_missed": side((weights < 0) & (filled == 0)),
    }


def _cut(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame.index < HOLDOUT_START]


def load_prices(datadir: Path, pairs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    closes, highs, lows, funding = {}, {}, {}, {}
    master = None
    btc = datadir / "futures" / f"{_stem('BTC/USDT:USDT')}-1h-futures.feather"
    master = pd.read_feather(btc).set_index("date").sort_index().index
    master = master[master < HOLDOUT_START]
    for pair in pairs:
        path = datadir / "futures" / f"{_stem(pair)}-1h-futures.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path).set_index("date").sort_index()
        df = df.loc[df.index < HOLDOUT_START].reindex(master)
        closes[pair] = df["close"]
        highs[pair] = df["high"]
        lows[pair] = df["low"]
        rate = datadir / "futures" / f"{_stem(pair)}-1h-funding_rate.feather"
        if rate.exists():
            fund = pd.read_feather(rate).set_index("date")["funding_rate"].sort_index()
            funding[pair] = fund.loc[fund.index < HOLDOUT_START].reindex(master)
        else:
            funding[pair] = pd.Series(0.0, index=master)
        if len(closes) % 40 == 0:
            print(f"loaded {len(closes)}", flush=True)
    return (
        pd.DataFrame(closes), pd.DataFrame(highs), pd.DataFrame(lows),
        pd.DataFrame(funding).fillna(0.0),
    )


def resample(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, funding: pd.DataFrame,
             rule: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if rule == "1h":
        return close, high, low, funding
    return (
        _cut(close.resample(rule).last()),
        _cut(high.resample(rule).max()),
        _cut(low.resample(rule).min()),
        _cut(funding.resample(rule).sum()),
    )


def load_oi(directory: Path, pairs: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    frames = {}
    for pair in pairs:
        path = directory / f"{pair.split('/')[0]}-1h.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        stamp = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        series = pd.Series(df["open_interest_contracts"].to_numpy(), index=stamp)
        series = series[series.index < HOLDOUT_START]
        series = series[~series.index.duplicated(keep="last")].sort_index()
        frames[pair] = series.resample("1D").last()
    if not frames:
        return pd.DataFrame(index=index)
    return pd.DataFrame(frames).reindex(index)


def _momentum_weights(close: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    tradable = eligible & close.notna() & close.shift(-1).notna()
    return quintile_weights(close.pct_change(), tradable)


def run(datadir: Path, universe: Path, oi_dir: Path) -> dict:
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    pairs = sorted({pair for members in months.values() for pair in members})
    if "BTC/USDT:USDT" not in pairs:
        pairs.append("BTC/USDT:USDT")
    print(f"pairs {len(pairs)}", flush=True)
    close_h, high_h, low_h, fund_h = load_prices(datadir, pairs)
    report: dict = {"pairs": len(close_h.columns), "holdout_loaded": False, "cells": {}}
    daily = None
    daily_weights = None
    for name, rule, periods in HORIZONS:
        close, high, low, funding = resample(close_h, high_h, low_h, fund_h, rule)
        bar = pd.Timedelta(hours=1 if name == "1h" else 4 if name == "4h" else 12 if name == "12h" else 24)
        eligible = eligible_mask(close.index, close.columns, months, bar)
        weights = _momentum_weights(close, eligible)
        frame = book_frame(weights, close, funding, TAKER, TAKER)
        cell = pack(frame, periods, "hypothesis")
        report["cells"][f"xs_momentum_{name}"] = cell
        print(f"xs_momentum_{name} passed={cell['passed']}", flush=True)
        if name == "24h":
            daily = (close, high, low, funding, eligible)
            daily_weights = weights
    close, high, low, funding, eligible = daily
    assert daily_weights is not None
    residual = residual_weights(close, eligible & close.notna())
    cell = pack(book_frame(residual, close, funding, TAKER, TAKER), 365, "hypothesis")
    report["cells"]["residual_revert_24h"] = cell
    print(f"residual passed={cell['passed']}", flush=True)

    oi = load_oi(oi_dir, list(close.columns), close.index)
    report["oi_names"] = int(oi.shape[1])
    cell = pack(book_frame(oi_weights(close, oi, eligible), close, funding, TAKER, TAKER), 365, "hypothesis")
    report["cells"]["oi_divergence_24h"] = cell
    print(f"oi names={oi.shape[1]} passed={cell['passed']}", flush=True)

    long_sig, short_sig = expansion_signals(close, eligible & close.notna())
    expansion = normalise(hold_after(long_sig, 5) - hold_after(short_sig, 5))
    cell = pack(book_frame(expansion, close, funding, TAKER, TAKER), 365, "hypothesis")
    report["cells"]["vol_expansion_5d"] = cell
    print(f"expansion passed={cell['passed']}", flush=True)

    filled = penetrate(daily_weights, close, low, high)
    maker = pack(book_frame(filled, close, funding, MAKER, TAKER), 365, "diagnostic")
    maker["adverse_selection"] = adverse_selection(daily_weights, filled, close)
    report["cells"]["xs_momentum_24h_maker"] = maker
    print("maker diagnostic", flush=True)

    scaled = scale_down(book_frame(daily_weights, close, funding, TAKER, TAKER))
    report["cells"]["xs_momentum_24h_voltarget"] = pack(scaled, 365, "diagnostic")

    ret = close.pct_change()
    features = [
        funding.rolling(7).sum(),
        ret.rolling(7).std(),
        ret,
    ]
    filtered = ml_filter(daily_weights, features, ret.shift(-1))
    cell = pack(book_frame(filtered, close, funding, TAKER, TAKER), 365, "hypothesis")
    report["cells"]["xs_momentum_24h_ml"] = cell
    print(f"ml passed={cell['passed']}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Iteration 20. Does not load the holdout.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--oi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.datadir, args.universe, args.oi)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
