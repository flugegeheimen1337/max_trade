"""Two pre-registered exploratory books on the development window only.

The rules below were fixed before the returns were read. Validation from
2025-05-06 and the holdout from 2026-02-15 are sliced out before a return is
computed. A passing cell is a candidate for a later independent check. It is
not a confirmed edge, and the position is not levered to reach 15 percent.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import (
    TAKER,
    book_frame,
    eligible_mask,
    quintile_weights,
)

SLIPPAGE = 0.0001
STRESS_ONE_WAY = 0.0011
DEV_START = pd.Timestamp("2023-01-01", tz="UTC")
DEV_END = pd.Timestamp("2025-05-06", tz="UTC")
SCREEN_END = pd.Timestamp("2024-01-01", tz="UTC")
HOLDOUT_START = pd.Timestamp("2026-02-15", tz="UTC")
ANNUAL_TARGET = 0.15
DRAWDOWN_LIMIT = -0.25
SHARPE_MIN = 0.5
MIN_REBALANCES = 30
FAMILY = 2

ROOT = Path(__file__).resolve().parents[1]
DATADIR = ROOT / "user_data" / "research" / "market" / "bybit_all"
UNIVERSE = DATADIR / "pit.json"
OI_DIR = ROOT / "user_data" / "research" / "market" / "open_interest"


def development_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Keep the development window. Validation and holdout stay out of the book."""
    kept = index[(index >= DEV_START) & (index < DEV_END)]
    if len(kept) and (kept.max() >= DEV_END or kept.max() >= HOLDOUT_START):
        raise SystemExit("a bar outside development reached the slice")
    return kept


def _metrics(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    window = frame[(frame.index >= start) & (frame.index < end)]
    if len(window) < 2:
        return {"status": "DATA_UNAVAILABLE"}
    net = window["gross"] - window["cost"]
    std = float(net.std(ddof=1))
    downside = net[net < 0]
    down_std = float(downside.std(ddof=1)) if len(downside) >= 2 else None
    step = 1.0 + net.to_numpy()
    ruined = np.flatnonzero(step <= 0)
    if len(ruined):
        step[ruined[0] + 1:] = 0.0
        step[ruined[0]] = 1e-12
    equity = np.cumprod(step)
    compounded = float(equity[-1] - 1)
    days = max(1, int(len(net)))
    peak = np.maximum.accumulate(equity)
    drawdown = float((equity / peak - 1.0).min())
    turnover = float(window["turnover"].sum())
    gross = float(window["gross"].sum())
    contributions = window.filter(like="c:").sum()
    profit = float(contributions[contributions > 0].sum())
    share = None if profit <= 0 else float(contributions.max() / profit)
    sharpe = float(net.mean() / std * math.sqrt(365)) if std > 0 else 0.0
    sortino = None if not down_std else float(net.mean() / down_std * math.sqrt(365))
    annualized = -1.0 if compounded <= -1 else float((1.0 + compounded) ** (365 / days) - 1)
    return {
        "days": days,
        "return": float(net.sum()),
        "return_gross": gross,
        "fee": float(window["fee"].sum()) if "fee" in window else None,
        "slippage": float(window["slippage"].sum()) if "slippage" in window else None,
        "funding_in_gross": True,
        "sharpe": sharpe,
        "sortino": sortino,
        "t": float(net.mean() / (std / math.sqrt(len(net)))) if std > 0 else 0.0,
        "max_drawdown": drawdown,
        "compounded": compounded,
        "annualized": annualized,
        "rebalances": int((window["turnover"] > 1e-9).sum()),
        "turnover": turnover,
        "breakeven_fee": (gross / turnover) if turnover > 0 else None,
        "top_coin_share": share,
        "top_coin": None if profit <= 0 else str(contributions.idxmax()).removeprefix("c:"),
        "stress_return": float((window["gross"] - window["turnover"] * STRESS_ONE_WAY).sum()),
    }


def decide(screen: dict, confirm: dict, *, concentration_ok: bool) -> dict:
    """Locked rule. The sign of the book is not reversed when the screen loses."""
    if screen.get("status") == "DATA_UNAVAILABLE" or confirm.get("status") == "DATA_UNAVAILABLE":
        return {"candidate": False, "stopped_on_screen": True, "reason": "no_data", "confirmed_profit": False}
    stopped = float(screen.get("sharpe") or 0) < 0
    passed = (
        not stopped
        and float(confirm.get("sharpe") or 0) >= SHARPE_MIN
        and float(confirm.get("annualized") or -1) >= ANNUAL_TARGET
        and float(confirm.get("max_drawdown") or -1) >= DRAWDOWN_LIMIT
        and int(confirm.get("rebalances") or 0) >= MIN_REBALANCES
        and float(confirm.get("stress_return") or -1) > 0
        and concentration_ok
    )
    reason = "screen_sharpe_negative" if stopped else ("candidate" if passed else "confirm_missed_bar")
    return {
        "candidate": bool(passed),
        "stopped_on_screen": bool(stopped),
        "reason": reason,
        "confirmed_profit": False,
        "family": FAMILY,
        "leverage": 1,
    }


def _with_slippage(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["fee"] = frame["cost"]
    out["slippage"] = frame["turnover"] * SLIPPAGE
    out["cost"] = out["fee"] + out["slippage"]
    return out


def _stem(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_")


def load_development(datadir: Path, pairs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    master_path = datadir / "futures" / f"{_stem('BTC/USDT:USDT')}-1h-futures.feather"
    master = pd.read_feather(master_path).set_index("date").sort_index().index
    master = development_index(master)
    closes, funding = {}, {}
    for pair in pairs:
        path = datadir / "futures" / f"{_stem(pair)}-1h-futures.feather"
        if not path.exists():
            continue
        frame = pd.read_feather(path).set_index("date").sort_index()
        frame = frame.reindex(master)
        closes[pair] = frame["close"]
        rate = datadir / "futures" / f"{_stem(pair)}-1h-funding_rate.feather"
        if rate.exists():
            fund = pd.read_feather(rate).set_index("date")["funding_rate"].sort_index()
            funding[pair] = fund.reindex(master)
        else:
            funding[pair] = pd.Series(0.0, index=master)
    close = pd.DataFrame(closes).resample("1D").last()
    fund = pd.DataFrame(funding).fillna(0.0).resample("1D").sum()
    close = close.loc[development_index(close.index)]
    fund = fund.reindex(close.index).fillna(0.0)
    if close.index.max() >= DEV_END:
        raise SystemExit("development slice leaked")
    return close, fund


def load_oi(directory: Path, pairs: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    frames = {}
    for pair in pairs:
        path = directory / f"{pair.split('/')[0]}-1h.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        stamp = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        series = pd.Series(frame["open_interest_contracts"].to_numpy(), index=stamp)
        series = series[series.index < DEV_END]
        series = series[~series.index.duplicated(keep="last")].sort_index()
        frames[pair] = series.resample("1D").last()
    if not frames:
        return pd.DataFrame(index=index)
    return pd.DataFrame(frames).reindex(index)


def oi_momentum_weights(close: pd.DataFrame, oi: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Long rising open interest, short falling. Rebalance every seventh day.

    The seven-day change is lagged a day. This is not the closed rule
    'price moved 1% and open interest fell'.
    """
    score = oi.pct_change(7).shift(1).replace([np.inf, -np.inf], np.nan)
    tradable = eligible & close.notna() & close.shift(-1).notna() & score.notna()
    raw = quintile_weights(score, tradable)
    keep = pd.Series(False, index=raw.index)
    keep.iloc[::7] = True
    return raw.where(keep).ffill(limit=6).fillna(0.0)


def eth_btc_weights(close: pd.DataFrame) -> pd.DataFrame:
    """One pair. Short ETH when its residual to BTC is rich, and the reverse.

    Beta and the residual scale use only earlier days. Hold at most ten days.
    Exit when the residual z is back inside 0.5. Exposure is scaled to 1.
    """
    eth_name, btc_name = "ETH/USDT:USDT", "BTC/USDT:USDT"
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    var = ret[btc_name].rolling(60).var().shift(1)
    beta = (ret[eth_name].rolling(60).cov(ret[btc_name]).shift(1) / var).replace([np.inf, -np.inf], np.nan)
    resid = ret[eth_name] - beta * ret[btc_name]
    scale = resid.rolling(60).std().shift(1)
    z = (resid / scale).replace([np.inf, -np.inf], np.nan)
    eth = np.zeros(len(close))
    btc = np.zeros(len(close))
    position = 0.0
    age = 0
    z_values = z.to_numpy()
    beta_values = beta.to_numpy()
    for i in range(len(close)):
        signal = z_values[i]
        hedge = beta_values[i]
        if position != 0:
            age += 1
            if not np.isfinite(signal) or abs(signal) < 0.5 or age >= 10:
                position = 0.0
                age = 0
        if position == 0 and np.isfinite(signal) and np.isfinite(hedge):
            if signal > 2:
                position = -1.0
                age = 0
            elif signal < -2:
                position = 1.0
                age = 0
        if position != 0 and np.isfinite(hedge):
            leg_eth = position
            leg_btc = -hedge * position
            gross = abs(leg_eth) + abs(leg_btc)
            if gross > 0:
                eth[i] = leg_eth / gross
                btc[i] = leg_btc / gross
    return pd.DataFrame({eth_name: eth, btc_name: btc}, index=close.index)


def _concentration(metrics: dict, limit: float | None) -> bool:
    if limit is None:
        return True
    share = metrics.get("top_coin_share")
    return share is not None and float(share) <= limit


def _study(name: str, frame: pd.DataFrame, *, coin_limit: float | None, note: str,
           btc: pd.Series | None = None) -> dict:
    screen = _metrics(frame, DEV_START, SCREEN_END)
    confirm = _metrics(frame, SCREEN_END, DEV_END)
    if btc is not None and confirm.get("status") != "DATA_UNAVAILABLE":
        window = frame[(frame.index >= SCREEN_END) & (frame.index < DEV_END)]
        net = window["gross"] - window["cost"]
        aligned = pd.concat([net.rename("net"), btc.reindex(net.index).rename("btc")], axis=1).dropna()
        confirm["btc_corr"] = None if len(aligned) < 30 else float(aligned["net"].corr(aligned["btc"]))
    concentration = _concentration(confirm, coin_limit)
    if btc is not None:
        corr = confirm.get("btc_corr")
        concentration = corr is not None and concentration and abs(float(corr)) < 0.3
    decision = decide(screen, confirm, concentration_ok=concentration)
    return {
        "name": name,
        "note": note,
        "screen": screen,
        "confirm": confirm,
        "decision": decision,
    }


def run(datadir: Path = DATADIR, universe: Path = UNIVERSE, oi_dir: Path = OI_DIR) -> dict:
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    months = {key: value for key, value in months.items() if "2023-01" <= key <= "2025-04"}
    pairs = sorted({pair for members in months.values() for pair in members})
    for required in ("BTC/USDT:USDT", "ETH/USDT:USDT"):
        if required not in pairs:
            pairs.append(required)
    close, funding = load_development(datadir, pairs)
    eligible = eligible_mask(close.index, close.columns, months, pd.Timedelta(days=1))
    oi = load_oi(oi_dir, list(close.columns), close.index)
    oi_frame = _with_slippage(book_frame(oi_momentum_weights(close, oi, eligible), close, funding, TAKER, TAKER))
    pair_close = close[["ETH/USDT:USDT", "BTC/USDT:USDT"]].dropna(how="any")
    pair_fund = funding.reindex(index=pair_close.index, columns=pair_close.columns).fillna(0.0)
    pair_frame = _with_slippage(book_frame(eth_btc_weights(pair_close), pair_close, pair_fund, TAKER, TAKER))
    btc_ret = close["BTC/USDT:USDT"].pct_change()
    report = {
        "holdout_loaded": False,
        "validation_scored": False,
        "development": [str(DEV_START.date()), str(DEV_END.date())],
        "screen": [str(DEV_START.date()), str(SCREEN_END.date())],
        "confirm": [str(SCREEN_END.date()), str(DEV_END.date())],
        "fee_one_way": TAKER,
        "slippage_one_way": SLIPPAGE,
        "leverage": 1,
        "family": FAMILY,
        "confirmed_profit": False,
        "oi_names": int(oi.shape[1]),
        "price_names": int(close.shape[1]),
        "studies": [
            _study(
                "oi_momentum_7d",
                oi_frame,
                coin_limit=0.5,
                note="weekly open-interest rank, not the closed price-and-OI divergence",
            ),
            _study(
                "eth_btc_residual_10d",
                pair_frame,
                coin_limit=None,
                note="one pair, ten-day cap, exit inside 0.5 z; correlation with BTC must stay under 0.3",
                btc=btc_ret,
            ),
        ],
    }
    report["candidates"] = sum(1 for item in report["studies"] if item["decision"]["candidate"])
    report["rejected"] = sum(1 for item in report["studies"] if not item["decision"]["candidate"])
    return report


def main() -> None:
    report = run()
    dest = ROOT / "research" / "snapshots" / "explore-reset.json"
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
                "confirm_drawdown": item["confirm"].get("max_drawdown"),
            }
            for item in report["studies"]
        ],
    }, indent=1))


if __name__ == "__main__":
    main()
