"""One pre-registered change to the 12h momentum book: wider exit than entry.

The original book is recomputed with the same functions as iteration 20. If that
reproduction misses the published development gross return, the run stops.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import (
    HOLDOUT_START,
    TAKER,
    WINDOWS,
    _momentum_weights,
    book_frame,
    eligible_mask,
    load_prices,
    resample,
)

PUBLISHED_12H_DEVELOPMENT_GROSS = 0.4695
ENTER = 0.20
HOLD = 0.35


def hac_t(values: np.ndarray, lag: int | None = None) -> float | None:
    """Newey-West t-statistic of the mean. Bartlett kernel."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    mean = float(x.mean())
    resid = x - mean
    if lag is None:
        lag = int(math.floor(4 * (n / 100) ** (2 / 9)))
    lag = max(1, min(lag, n // 4))
    gamma0 = float(np.dot(resid, resid) / n)
    acc = gamma0
    for step in range(1, lag + 1):
        gamma = float(np.dot(resid[step:], resid[:-step]) / n)
        acc += 2 * (1 - step / (lag + 1)) * gamma
    if acc <= 0:
        return None
    se = math.sqrt(acc / n)
    if se == 0:
        return None
    return mean / se


def hysteresis_state(score: pd.DataFrame, eligible: pd.DataFrame, enter: float = ENTER,
                     hold: float = HOLD) -> pd.DataFrame:
    """Enter in the outer band and stay while the name remains inside the wider band."""
    ranked = score.where(eligible)
    count = ranked.notna().sum(axis=1).to_numpy()
    order = ranked.rank(axis=1, method="first", ascending=True).to_numpy()
    n, m = order.shape
    state = np.zeros((n, m), dtype=float)
    prev = np.zeros(m, dtype=float)
    for i in range(n):
        c = count[i]
        o = order[i]
        valid = np.isfinite(o) & (c >= 10)
        long_enter = valid & (o > c * (1 - enter))
        long_keep = valid & (o > c * (1 - hold))
        short_enter = valid & (o <= c * enter)
        short_keep = valid & (o <= c * hold)
        nxt = np.zeros(m, dtype=float)
        nxt[(prev == 1) & long_keep] = 1
        nxt[(prev == -1) & short_keep] = -1
        flat = prev == 0
        nxt[flat & long_enter] = 1
        nxt[flat & short_enter & (nxt == 0)] = -1
        state[i] = nxt
        prev = nxt
    return pd.DataFrame(state, index=score.index, columns=score.columns)


def neutral_book(state: pd.DataFrame) -> pd.DataFrame:
    """Each side sums to one half. A bar with only one side is flat."""
    long = (state > 0).astype(float)
    short = (state < 0).astype(float)
    n_long = long.sum(axis=1)
    n_short = short.sum(axis=1)
    both = (n_long > 0) & (n_short > 0)
    weights = long.div(n_long.replace(0, np.nan), axis=0).fillna(0.0) * 0.5
    weights = weights - short.div(n_short.replace(0, np.nan), axis=0).fillna(0.0) * 0.5
    return weights.where(both, 0.0)


def holding_bars(state: pd.DataFrame) -> float | None:
    lengths: list[int] = []
    values = state.to_numpy()
    for col in range(values.shape[1]):
        column = values[:, col]
        i = 0
        while i < len(column):
            if column[i] == 0:
                i += 1
                continue
            j = i + 1
            while j < len(column) and column[j] == column[i]:
                j += 1
            lengths.append(j - i)
            i = j
    if not lengths:
        return None
    return float(np.mean(lengths))


def window_row(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, periods: int,
               hold_bars: float | None, bar_hours: float) -> dict:
    window = frame[(frame.index >= start) & (frame.index < end)]
    net = window["gross"] - window["cost"]
    if len(net) < 10:
        return {"status": "DATA_UNAVAILABLE"}
    std = float(net.std(ddof=1))
    gross = window["gross"]
    gstd = float(gross.std(ddof=1))
    turnover = float(window["turnover"].sum())
    gross_sum = float(gross.sum())
    curve = net.cumsum()
    return {
        "bars": int(len(net)),
        "return": float(net.sum()),
        "return_gross": gross_sum,
        "cost": float(window["cost"].sum()),
        "turnover_per_bar": float(window["turnover"].mean()),
        "breakeven_fee": (gross_sum / turnover) if turnover > 0 else None,
        "sharpe": float(net.mean() / std * math.sqrt(periods)) if std > 0 else 0.0,
        "gross_t_hac": hac_t(gross.to_numpy()),
        "net_t_hac": hac_t(net.to_numpy()),
        "max_drawdown": float((curve - curve.cummax()).min()),
        "avg_holding_bars": hold_bars,
        "avg_holding_hours": None if hold_bars is None else hold_bars * bar_hours,
    }


def fee_samples(frame: pd.DataFrame, fee: float, n: int = 5) -> list[dict]:
    rows = frame[frame["turnover"] > 0].head(n)
    out = []
    for stamp, row in rows.iterrows():
        expected = float(row["turnover"] * fee)
        out.append({
            "time": str(stamp),
            "turnover": float(row["turnover"]),
            "cost": float(row["cost"]),
            "turnover_times_fee": expected,
            "gap": float(row["cost"] - expected),
        })
    return out


def run(datadir: Path, universe: Path) -> dict:
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    pairs = sorted({pair for members in months.values() for pair in members})
    close_h, high_h, low_h, fund_h = load_prices(datadir, pairs)
    close, _, _, funding = resample(close_h, high_h, low_h, fund_h, "12h")
    if close.index.max() >= HOLDOUT_START:
        raise SystemExit("holdout bar reached the 12h book")
    eligible = eligible_mask(close.index, close.columns, months, pd.Timedelta(hours=12))
    original = _momentum_weights(close, eligible)
    original_frame = book_frame(original, close, funding, TAKER, TAKER)
    published = original_frame[(original_frame.index >= WINDOWS["development"][0])
                               & (original_frame.index < WINDOWS["development"][1])]["gross"].sum()
    if abs(float(published) - PUBLISHED_12H_DEVELOPMENT_GROSS) > 0.01:
        raise SystemExit(f"12h book did not reproduce: {published} != {PUBLISHED_12H_DEVELOPMENT_GROSS}")
    state = hysteresis_state(close.pct_change(), eligible & close.notna() & close.shift(-1).notna())
    weights = neutral_book(state)
    frame = book_frame(weights, close, funding, TAKER, TAKER)
    periods = 2 * 365
    report = {
        "holdout_loaded": False,
        "reproduction_development_gross": float(published),
        "fee_samples_original": fee_samples(original_frame, TAKER),
        "original": {},
        "hysteresis": {},
    }
    for name, span in WINDOWS.items():
        part = state[(state.index >= span[0]) & (state.index < span[1])]
        report["original"][name] = window_row(original_frame, *span, periods, None, 12)
        report["hysteresis"][name] = window_row(frame, *span, periods, holding_bars(part), 12)
    h = report["hysteresis"]
    gross_ok = all((h[name].get("gross_t_hac") or 0) >= 2 for name in ("development", "validation"))
    net_ok = all(h[name].get("return", 0) > 0 for name in ("development", "validation"))
    report["passed"] = bool(gross_ok and net_ok)
    report["closed"] = not report["passed"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="12h momentum with one hysteresis rule. No holdout.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.datadir, args.universe, )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "closed": report["closed"],
                      "reproduction": report["reproduction_development_gross"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
