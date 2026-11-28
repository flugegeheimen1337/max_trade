"""Daily portfolio tests for market-neutral and low-turnover hypotheses.

Weights are computed from data up to the close of day d and held through day d+1.
Funding settled at 00:00 of day d+2 belongs to the day d+1 position, so daily
funding is summed over (day start, next day start]. Gross exposure is 1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.signal_scan import bh_reject

SPOT_FEE = 0.001
HOLDOUT_LABEL = "holdout"


def _file(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_")


def daily_close(path: Path) -> pd.Series:
    df = pd.read_feather(path)[["date", "close"]]
    return df.set_index("date")["close"].resample("1D").last()


def daily_funding(path: Path) -> pd.Series:
    return funding_by_day(pd.read_feather(path)[["date", "funding_rate"]])


def funding_by_day(df: pd.DataFrame) -> pd.Series:
    shifted = df.assign(date=df["date"] - pd.Timedelta(microseconds=1))
    return shifted.set_index("date")["funding_rate"].resample("1D").sum()


def load_panel(datadir: Path, pairs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes, funding = {}, {}
    for pair in pairs:
        base = datadir / "futures" / _file(pair)
        price = Path(f"{base}-1h-futures.feather")
        rate = Path(f"{base}-1h-funding_rate.feather")
        if price.exists():
            closes[pair] = daily_close(price)
        if rate.exists():
            funding[pair] = daily_funding(rate)
    closes = pd.DataFrame(closes).sort_index()
    funding = pd.DataFrame(funding).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    return closes, funding


def universe_mask(index: pd.DatetimeIndex, columns: pd.Index, months: dict[str, list[str]]) -> pd.DataFrame:
    """Membership for the day the weight is held, i.e. the day after it is computed."""
    held = (index + pd.Timedelta(days=1)).strftime("%Y-%m")
    mask = pd.DataFrame(False, index=index, columns=columns)
    for month in held.unique():
        rows = held == month
        members = [pair for pair in months.get(month, []) if pair in columns]
        mask.loc[rows, members] = True
    return mask


def rank_long_short(score: pd.DataFrame, eligible: pd.DataFrame, k: int, long_high: bool) -> pd.DataFrame:
    weights = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    for day, row in score.where(eligible).iterrows():
        row = row.dropna()
        if len(row) < 2 * k:
            continue
        ordered = row.sort_values()
        low, high = ordered.index[:k], ordered.index[-k:]
        longs, shorts = (high, low) if long_high else (low, high)
        weights.loc[day, longs] = 0.5 / k
        weights.loc[day, shorts] = -0.5 / k
    return weights


def hold_every(weights: pd.DataFrame, period: int, start: pd.Timestamp) -> pd.DataFrame:
    """Keep weights from rebalance days only; other days carry the last rebalance."""
    offset = (weights.index - start).days
    rebalance = np.asarray((offset >= 0) & (offset % period == 0))
    kept = weights.copy()
    kept.loc[~rebalance] = np.nan
    return kept.ffill().fillna(0.0)


def portfolio_returns(weights: pd.DataFrame, closes: pd.DataFrame, funding: pd.DataFrame, fee: float) -> pd.DataFrame:
    held = weights.shift(1).fillna(0.0)
    price = closes.pct_change(fill_method=None).fillna(0.0)
    contribution = held * (price - funding)
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    return pd.DataFrame({
        "gross": contribution.sum(axis=1),
        "cost": turnover * fee,
        "turnover": turnover,
    }).join(contribution.add_prefix("c:"))


def strategy_weights(name: str, closes: pd.DataFrame, funding: pd.DataFrame, eligible: pd.DataFrame,
                     start: pd.Timestamp) -> pd.DataFrame:
    if name == "funding_carry":
        score = funding.rolling(3).mean()
        return rank_long_short(score, eligible & closes.notna(), 3, long_high=False)
    if name == "xs_momentum_weekly":
        score = closes / closes.shift(28) - 1
        return hold_every(rank_long_short(score, eligible, 3, long_high=True), 7, start)
    if name == "xs_reversal_weekly":
        score = closes / closes.shift(7) - 1
        return hold_every(rank_long_short(score, eligible, 3, long_high=False), 7, start)
    if name == "ts_momentum_weekly":
        score = closes / closes.shift(28) - 1
        valid = eligible & score.notna()
        sign = np.sign(score).where(valid, 0.0)
        count = valid.sum(axis=1).replace(0, np.nan)
        return hold_every(sign.div(count, axis=0).fillna(0.0), 7, start)
    if name == "btc_hold":
        weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
        weights["BTC/USDT:USDT"] = 1.0
        return weights
    raise ValueError(name)


def cash_and_carry(datadir: Path, closes: pd.DataFrame, funding: pd.DataFrame, fee: float,
                   spot_fee: float) -> pd.DataFrame:
    frames = []
    for base in ("BTC", "ETH"):
        pair = f"{base}/USDT:USDT"
        spot = daily_close(datadir / f"{base}_USDT-1h.feather").reindex(closes.index)
        active = (funding[pair].rolling(7).mean() > 0) & spot.notna() & closes[pair].notna()
        weight = active.astype(float) * 0.25
        held = weight.shift(1).fillna(0.0)
        spot_ret = spot.pct_change(fill_method=None).fillna(0.0)
        perp_ret = closes[pair].pct_change(fill_method=None).fillna(0.0)
        contribution = held * (spot_ret - perp_ret + funding[pair])
        turnover = held.diff().abs().fillna(held.abs())
        frames.append(pd.DataFrame({
            f"c:{pair}": contribution,
            "gross": contribution,
            "cost": turnover * (fee + spot_fee),
            "turnover": 2 * turnover,
        }))
    combined = frames[0].copy()
    for column in ("gross", "cost", "turnover"):
        combined[column] = frames[0][column] + frames[1][column]
    combined["c:ETH/USDT:USDT"] = frames[1]["c:ETH/USDT:USDT"]
    return combined


def metrics(daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    window = daily[(daily.index >= start) & (daily.index < end)]
    net = window["gross"] - window["cost"]
    if net.empty:
        return {"status": "DATA_UNAVAILABLE"}
    std = net.std(ddof=1)
    curve = net.cumsum()
    contributions = window.filter(like="c:").sum()
    profit = contributions[contributions > 0].sum()
    return {
        "days": int(len(net)),
        "return": float(net.sum()),
        "return_gross": float(window["gross"].sum()),
        "sharpe": float(net.mean() / std * math.sqrt(365)) if std > 0 else 0.0,
        "max_drawdown": float((curve - curve.cummax()).min()),
        "turnover_per_day": float(window["turnover"].mean()),
        "cost": float(window["cost"].sum()),
        "coins_traded": int((contributions != 0).sum()),
        "coins_positive_share": float((contributions > 0).sum() / max((contributions != 0).sum(), 1)),
        "top_coin_share": float(contributions.max() / profit) if profit > 0 else None,
        "top_coin": contributions.idxmax().removeprefix("c:") if profit > 0 else None,
        "exposed_days": int((window.filter(like="c:").abs().sum(axis=1) > 0).sum()),
    }


def passes(result: dict) -> dict:
    checks = {}
    for label in ("early", "development", "validation"):
        m = result["taker"].get(label, {})
        checks[f"{label}_positive_sharpe05"] = bool(m.get("return", 0) > 0 and m.get("sharpe", 0) >= 0.5)
    checks["development_stress_positive"] = bool(result["stress"]["development"].get("return", 0) > 0)
    share = result["taker"]["development"].get("top_coin_share")
    checks["development_top_coin_le_50"] = share is not None and share <= 0.5
    checks["passed"] = all(checks.values())
    return checks


def hour_of_day(datadir: Path, pairs: list[str], windows: dict, fee: float, q: float) -> dict:
    frames = []
    for pair in pairs:
        path = datadir / "futures" / f"{_file(pair)}-1h-futures.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path)[["date", "open", "close"]]
        df["ret"] = df["close"] / df["open"] - 1
        df["pair"] = pair
        frames.append(df[["date", "pair", "ret"]])
    data = pd.concat(frames, ignore_index=True)

    def stats(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        part = data[(data["date"] >= start) & (data["date"] < end)]
        cluster = part.groupby("date")["ret"].mean()
        excess = cluster - cluster.mean()
        rows = []
        for hour, group in excess.groupby(excess.index.hour):
            n = len(group)
            t = group.mean() / (group.std(ddof=1) / math.sqrt(n))
            raw = cluster[cluster.index.hour == hour]
            rows.append({"hour": int(hour), "n": n, "mean_excess": float(group.mean()),
                         "mean_raw": float(raw.mean()), "t": float(t),
                         "p": float(math.erfc(abs(t) / math.sqrt(2)))})
        return pd.DataFrame(rows)

    early = stats(*windows["early"])
    early["fdr_pass"] = bh_reject(early["p"].to_numpy(), q)
    development = stats(*windows["development"])
    merged = early.merge(development, on="hour", suffixes=("", "_dev"))
    merged["passed"] = (
        merged["fdr_pass"]
        & (np.sign(merged["mean_excess"]) == np.sign(merged["mean_excess_dev"]))
        & (merged["p_dev"] < 0.05)
        & (merged["mean_raw_dev"].abs() > 2 * fee)
    )
    return {"tests": int(len(early)), "fdr_pass": int(early["fdr_pass"].sum()),
            "passed": int(merged["passed"].sum()), "hours": json.loads(merged.to_json(orient="records"))}


STRATEGIES = ("funding_carry", "xs_momentum_weekly", "xs_reversal_weekly", "ts_momentum_weekly",
              "cash_and_carry", "btc_hold")


def parse_windows(values: list[str]) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    out = {}
    for value in values:
        label, span = value.split("=")
        a, b = span.split("-")
        out[label] = (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily portfolio hypothesis tests.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--windows", nargs="+", required=True, help="label=YYYYMMDD-YYYYMMDD")
    parser.add_argument("--fee", type=float, required=True)
    parser.add_argument("--stress-fee", type=float, required=True)
    parser.add_argument("--holdout", nargs="*", default=[], help="strategies that passed the protocol")
    parser.add_argument("--previous", type=Path, help="earlier results, required with --holdout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    if HOLDOUT_LABEL in windows and not args.holdout:
        raise SystemExit("holdout window needs --holdout with strategies that passed")
    if args.holdout:
        previous = json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else {}
        failed = [s for s in args.holdout if not previous.get("strategies", {}).get(s, {}).get("checks", {}).get("passed")]
        if failed:
            raise SystemExit(f"not passed in earlier windows: {failed}")
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    closes, funding = load_panel(args.datadir, args.pairs)
    eligible = universe_mask(closes.index, closes.columns, months) & closes.notna()
    first = min(start for start, _ in windows.values())
    names = args.holdout or list(STRATEGIES)
    report: dict = {"windows": {k: [str(a.date()), str(b.date())] for k, (a, b) in windows.items()},
                    "fee": args.fee, "stress_fee": args.stress_fee, "strategies": {}}
    for name in names:
        result = {}
        for label, fee, spot_fee in (("taker", args.fee, SPOT_FEE), ("stress", args.stress_fee, SPOT_FEE)):
            if name == "cash_and_carry":
                daily = cash_and_carry(args.datadir, closes, funding, fee, spot_fee)
            else:
                weights = strategy_weights(name, closes, funding, eligible, first)
                daily = portfolio_returns(weights, closes, funding, fee)
            result[label] = {w: metrics(daily, *span) for w, span in windows.items()}
        if not args.holdout and name != "btc_hold":
            result["checks"] = passes(result)
        report["strategies"][name] = result
        row = " ".join(f"{w}: ret={m.get('return', float('nan')):+.3f} sh={m.get('sharpe', float('nan')):+.2f}"
                       for w, m in result["taker"].items())
        print(f"{name:20s} {row} passed={result.get('checks', {}).get('passed')}", flush=True)
    if not args.holdout:
        report["hour_of_day"] = hour_of_day(args.datadir, args.pairs, windows, args.fee, 0.05)
        print("hour_of_day", {k: report["hour_of_day"][k] for k in ("tests", "fdr_pass", "passed")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
