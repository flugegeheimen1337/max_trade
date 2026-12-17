"""Two mechanisms that are not a retune of a closed book.

Rules were fixed before these returns were read. Validation and the holdout
stay outside the slice. The rejected ETH/BTC pair is not loaded and its
thresholds are not searched. A pass is a candidate, not confirmed profit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import TAKER, book_frame, eligible_mask, quintile_weights
from research.explore_reset import (
    DEV_END,
    DEV_START,
    SCREEN_END,
    _metrics,
    _with_slippage,
    decide,
    load_development,
)

# Two new tests. A two-sided 5% normal threshold is 1.96; Bonferroni across
# this family raises it to 2.24. The 15% / 0.5 / 25% bars are unchanged.
FAMILY = 2
T_MIN = 2.24
FORMATION = 28
BETA_WINDOW = 60
REBALANCE_EVERY = 7
HOLD_STRESS = 5
STRESS_ACTIVE_MAX = 0.40
DISTINCT_MAX = 0.80
BTC = "BTC/USDT:USDT"
ROOT = Path(__file__).resolve().parents[1]


def residual_momentum_weights(close: pd.DataFrame, eligible: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Long coins whose residual to BTC rose over 28 days. Rebalance weekly.

    Beta is known from earlier days. The formation sum is lagged one day.
    Raw 28-day price momentum is returned only so the book can be refused
    when it is the same ranking as the closed momentum test.
    """
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    btc = ret[BTC]
    var = btc.rolling(BETA_WINDOW).var().shift(1)
    resid = {}
    for col in close.columns:
        if col == BTC:
            continue
        beta = ret[col].rolling(BETA_WINDOW).cov(btc).shift(1) / var
        beta = beta.replace([np.inf, -np.inf], np.nan)
        resid[col] = ret[col] - beta * btc
    residual = pd.DataFrame(resid, index=close.index)
    score = residual.rolling(FORMATION).sum().shift(1)
    raw = close.pct_change(FORMATION).shift(1)
    tradable = eligible.reindex(columns=score.columns).fillna(False) & score.notna()
    ranked = quintile_weights(score, tradable)
    keep = pd.Series(False, index=ranked.index)
    keep.iloc[::REBALANCE_EVERY] = True
    weights = ranked.where(keep).ffill(limit=REBALANCE_EVERY - 1).fillna(0.0)
    return weights, score, raw.reindex(columns=score.columns)


def stress_low_beta_weights(close: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """After a BTC volatility shock, long low beta and short high beta for five days.

    The shock is yesterday's five-day volatility above the 90th percentile of
    the prior 120 days. Today's return does not enter the trigger.
    """
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    btc = ret[BTC]
    vol = btc.rolling(5).std()
    threshold = vol.rolling(120).quantile(0.9).shift(1)
    stress = (vol.shift(1) > threshold).fillna(False)
    var = btc.rolling(BETA_WINDOW).var().shift(1)
    beta = {}
    for col in close.columns:
        if col == BTC:
            continue
        beta[col] = (ret[col].rolling(BETA_WINDOW).cov(btc).shift(1) / var).replace([np.inf, -np.inf], np.nan)
    score = -pd.DataFrame(beta, index=close.index)
    tradable = score.notna() & close.reindex(columns=score.columns).notna()
    ranked = quintile_weights(score, tradable).where(stress)
    weights = ranked.ffill(limit=HOLD_STRESS - 1).fillna(0.0)
    return weights, stress


def median_cross_section_corr(left: pd.DataFrame, right: pd.DataFrame) -> float | None:
    found = []
    for stamp in left.index[::REBALANCE_EVERY]:
        a = left.loc[stamp]
        b = right.reindex(columns=left.columns).loc[stamp]
        mask = a.notna() & b.notna()
        if int(mask.sum()) < 10:
            continue
        value = a[mask].corr(b[mask])
        if np.isfinite(value):
            found.append(float(value))
    if not found:
        return None
    return float(np.median(found))


def without_best_days(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, days: int = 5) -> dict:
    """Zero the best net days. A result that needs them is not a book."""
    window = frame[(frame.index >= start) & (frame.index < end)]
    net = window["gross"] - window["cost"]
    stripped = frame.copy()
    best = net.nlargest(min(days, len(net))).index
    columns = [name for name in stripped.columns if name == "gross" or name == "cost" or name == "turnover" or name == "fee" or name == "slippage" or name.startswith("c:")]
    stripped.loc[best, columns] = 0.0
    return _metrics(stripped, start, end)


def _still_clears(metrics: dict) -> bool:
    if metrics.get("status") == "DATA_UNAVAILABLE":
        return False
    return (
        float(metrics.get("sharpe") or 0) >= 0.5
        and float(metrics.get("annualized") or -1) >= 0.15
        and float(metrics.get("max_drawdown") or -1) >= -0.25
        and float(metrics.get("t") or 0) >= T_MIN
    )


def judge(screen: dict, confirm: dict, *, concentration_ok: bool, robust: dict, extra_ok: bool, extra_reason: str) -> dict:
    decision = decide(screen, confirm, concentration_ok=concentration_ok)
    decision["family"] = FAMILY
    decision["t_min"] = T_MIN
    if not decision["candidate"]:
        return decision
    if float(confirm.get("t") or 0) < T_MIN:
        decision["candidate"] = False
        decision["reason"] = "multiple_testing"
        return decision
    if not _still_clears(robust):
        decision["candidate"] = False
        decision["reason"] = "few_lucky_days"
        return decision
    if not extra_ok:
        decision["candidate"] = False
        decision["reason"] = extra_reason
    return decision


def _book(weights: pd.DataFrame, close: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    columns = list(weights.columns)
    return _with_slippage(book_frame(
        weights,
        close.reindex(columns=columns),
        funding.reindex(columns=columns).fillna(0.0),
        TAKER,
        TAKER,
    ))


def run(datadir=None, universe=None) -> dict:
    from research.explore_reset import DATADIR, UNIVERSE
    datadir = DATADIR if datadir is None else datadir
    universe = UNIVERSE if universe is None else universe
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    months = {key: value for key, value in months.items() if "2023-01" <= key <= "2025-04"}
    pairs = sorted({pair for members in months.values() for pair in members})
    if BTC not in pairs:
        pairs.append(BTC)
    close, funding = load_development(datadir, pairs)
    if close.index.max() >= DEV_END:
        raise SystemExit("development slice leaked")
    eligible = eligible_mask(close.index, close.columns, months, pd.Timedelta(days=1))
    residual_w, residual_score, raw_score = residual_momentum_weights(close, eligible)
    distinct = median_cross_section_corr(residual_score, raw_score)
    residual_frame = _book(residual_w, close, funding)
    residual_screen = _metrics(residual_frame, DEV_START, SCREEN_END)
    residual_confirm = _metrics(residual_frame, SCREEN_END, DEV_END)
    btc_ret = close[BTC].pct_change()
    for label, metrics, start, end in (
        ("screen", residual_screen, DEV_START, SCREEN_END),
        ("confirm", residual_confirm, SCREEN_END, DEV_END),
    ):
        window = residual_frame[(residual_frame.index >= start) & (residual_frame.index < end)]
        net = window["gross"] - window["cost"]
        aligned = pd.concat([net.rename("net"), btc_ret.reindex(net.index).rename("btc")], axis=1).dropna()
        metrics["btc_corr"] = None if len(aligned) < 30 else float(aligned["net"].corr(aligned["btc"]))
    residual_corr = residual_confirm.get("btc_corr")
    residual_decision = judge(
        residual_screen,
        residual_confirm,
        concentration_ok=_share_ok(residual_confirm) and residual_corr is not None and abs(float(residual_corr)) < 0.3,
        robust=without_best_days(residual_frame, SCREEN_END, DEV_END),
        extra_ok=distinct is not None and distinct <= DISTINCT_MAX,
        extra_reason="not_distinct_from_closed_momentum",
    )

    stress_w, stress = stress_low_beta_weights(close)
    stress_frame = _book(stress_w, close, funding)
    confirm_w = stress_w[(stress_w.index >= SCREEN_END) & (stress_w.index < DEV_END)]
    active = float((confirm_w.abs().sum(axis=1) > 0).mean()) if len(confirm_w) else 0.0
    control_w = pd.DataFrame(0.0, index=close.index, columns=[BTC])
    control_w.loc[stress_w.abs().sum(axis=1) > 0, BTC] = -0.5
    control_frame = _book(control_w, close, funding)
    stress_screen = _metrics(stress_frame, DEV_START, SCREEN_END)
    stress_confirm = _metrics(stress_frame, SCREEN_END, DEV_END)
    control_confirm = _metrics(control_frame, SCREEN_END, DEV_END)
    beats_control = (
        control_confirm.get("status") != "DATA_UNAVAILABLE"
        and float(stress_confirm.get("return") or -1) > float(control_confirm.get("return") or 0)
    )
    stress_decision = judge(
        stress_screen,
        stress_confirm,
        concentration_ok=_share_ok(stress_confirm),
        robust=without_best_days(stress_frame, SCREEN_END, DEV_END),
        extra_ok=active <= STRESS_ACTIVE_MAX and beats_control,
        extra_reason="not_a_regime" if active > STRESS_ACTIVE_MAX else "only_short_btc",
    )
    studies = [
        {
            "name": "residual_momentum_28d",
            "note": "28-day residual to BTC, weekly rebalance, dollar neutral",
            "screen": residual_screen,
            "confirm": residual_confirm,
            "without_best_five_days": without_best_days(residual_frame, SCREEN_END, DEV_END),
            "score_corr_with_raw_momentum": distinct,
            "decision": residual_decision,
        },
        {
            "name": "stress_low_minus_high_beta",
            "note": "five-day low-beta minus high-beta only after a BTC volatility shock",
            "screen": stress_screen,
            "confirm": stress_confirm,
            "without_best_five_days": without_best_days(stress_frame, SCREEN_END, DEV_END),
            "confirm_active_fraction": active,
            "short_btc_control_confirm": control_confirm,
            "decision": stress_decision,
        },
    ]
    return {
        "holdout_loaded": False,
        "validation_scored": False,
        "eth_btc_retuned": False,
        "development": [str(DEV_START.date()), str(DEV_END.date())],
        "screen": [str(DEV_START.date()), str(SCREEN_END.date())],
        "confirm": [str(SCREEN_END.date()), str(DEV_END.date())],
        "fee_one_way": TAKER,
        "slippage_one_way": 0.0001,
        "leverage": 1,
        "family": FAMILY,
        "t_min": T_MIN,
        "confirmed_profit": False,
        "not_run": [
            {"name": "basket_residual_reversion", "reason": "same residual-to-BTC reversion as iteration 20 and the rejected ETH/BTC pair"},
            {"name": "futures_term_premium", "reason": "dated files are delisted perpetuals, not a futures curve; funding carry is already closed"},
        ],
        "studies": studies,
        "candidates": sum(1 for item in studies if item["decision"]["candidate"]),
        "rejected": sum(1 for item in studies if not item["decision"]["candidate"]),
    }


def _share_ok(metrics: dict) -> bool:
    share = metrics.get("top_coin_share")
    return share is not None and float(share) <= 0.5


def main() -> None:
    report = run()
    dest = ROOT / "research" / "snapshots" / "explore-mechanisms.json"
    dest.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidates": report["candidates"],
        "rejected": report["rejected"],
        "studies": [
            {
                "name": item["name"],
                "reason": item["decision"]["reason"],
                "screen_sharpe": item["screen"].get("sharpe"),
                "confirm_sharpe": item["confirm"].get("sharpe"),
                "confirm_annualized": item["confirm"].get("annualized"),
                "confirm_t": item["confirm"].get("t"),
                "confirm_drawdown": item["confirm"].get("max_drawdown"),
            }
            for item in report["studies"]
        ],
    }, indent=1))


if __name__ == "__main__":
    main()
