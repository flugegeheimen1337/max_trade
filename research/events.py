"""Iteration 12 event families evaluated as trades (docs/futures-iteration-12-protocol.md).

Every family turns candles into trades: entry at a bar open, exit at a later bar
open, a direction, taker fees and the funding settled strictly between entry and
exit. Trades of one configuration never overlap within a pair. Evaluation books
them into 5% slots with at most 20 open, like iteration 10.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.portfolio import HOLDOUT_LABEL, parse_windows
from research.signal_scan import volume_profile
from research.trade_test import book

FEE = 0.00055
SLOT = 0.05
LISTING_START = pd.Timestamp("2021-01-01", tz="UTC")
SETTLEMENT_HOURS = (0, 8, 16)
FAMILIES = ("listings", "btc_lag", "time", "cascade", "ml", "analog_long")


def funding_between(rates: pd.Series, entry: pd.DatetimeIndex, exit_: pd.DatetimeIndex) -> np.ndarray:
    """Sum of settlements strictly after entry and strictly before exit."""
    if rates is None or not len(rates):
        return np.zeros(len(entry))
    cumulative = rates.sort_index().cumsum()
    values = cumulative.to_numpy()
    index = cumulative.index

    def upto(times: pd.DatetimeIndex, side: str) -> np.ndarray:
        pos = index.searchsorted(times, side=side) - 1
        return np.where(pos >= 0, values[np.clip(pos, 0, None)], 0.0)

    return upto(exit_, "left") - upto(entry, "right")


def make_trades(df: pd.DataFrame, entry_idx: np.ndarray, hold: int, direction, rates: pd.Series | None,
                pair: str) -> pd.DataFrame:
    """Trades entering at the open of `entry_idx` and leaving `hold` bars later, without overlap."""
    entry_idx = np.asarray(entry_idx, dtype=int)
    direction = np.broadcast_to(np.asarray(direction, dtype=float), entry_idx.shape)
    order = np.argsort(entry_idx, kind="stable")
    entry_idx, direction = entry_idx[order], direction[order]
    keep, free_from = [], -1
    for n, i in enumerate(entry_idx):
        if i >= free_from and 0 <= i < len(df) - 1:
            keep.append(n)
            free_from = i + hold
    if not keep:
        return pd.DataFrame(columns=["entry", "exit", "net", "direction", "pair"])
    entry_idx, direction = entry_idx[keep], direction[keep]
    opens = df["open"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    dates = pd.DatetimeIndex(df["date"])
    exit_idx = entry_idx + hold
    inside = exit_idx < len(df)
    exit_price = np.where(inside, opens[np.clip(exit_idx, 0, len(df) - 1)], closes[-1])
    step = dates[1] - dates[0] if len(dates) > 1 else pd.Timedelta(hours=1)
    exit_time = dates[np.clip(exit_idx, 0, len(df) - 1)].where(inside, dates[-1] + step)
    entry_time = dates[entry_idx]
    gross = direction * (exit_price / opens[entry_idx] - 1)
    paid = funding_between(rates, entry_time, exit_time)
    net = gross - direction * paid - 2 * FEE
    return pd.DataFrame({"entry": entry_time, "exit": exit_time, "net": net, "direction": direction, "pair": pair})


def _stem(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_")


def load_members(datadir: Path, months: dict) -> dict[str, tuple[pd.DataFrame, pd.Series, np.ndarray]]:
    """Hourly candles, funding and month membership of every pair that was ever in the set."""
    out = {}
    for pair in sorted({p for members in months.values() for p in members}):
        path = datadir / "futures" / f"{_stem(pair)}-1h-futures.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path).reset_index(drop=True)
        rate_path = datadir / "futures" / f"{_stem(pair)}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
        out[pair] = (df, rates, member)
    return out


def last_rate(df: pd.DataFrame, rates: pd.Series, at: pd.Series) -> np.ndarray:
    """Most recent settled funding rate at or before each time in `at`."""
    if not len(rates):
        return np.full(len(at), np.nan)
    known = rates.sort_index()
    pos = known.index.searchsorted(pd.DatetimeIndex(at), side="right") - 1
    return np.where(pos >= 0, known.to_numpy()[np.clip(pos, 0, None)], np.nan)


# 1. Listings -----------------------------------------------------------------

def listings(datadir: Path, months: dict) -> dict[str, list[pd.DataFrame]]:
    items = json.loads((datadir / "instruments.json").read_text(encoding="utf-8"))
    configs: dict[str, list[pd.DataFrame]] = {}
    for item in items:
        launch = pd.Timestamp(item["launch_ms"], unit="ms", tz="UTC")
        if launch < LISTING_START:
            continue
        path = datadir / "daily" / f"{item['symbol']}.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path).reset_index(drop=True)
        if df.empty or df["date"].iloc[0] > launch.floor("D") + pd.Timedelta(days=2):
            continue
        rate_path = datadir / "daily" / f"{item['symbol']}-funding.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        for day in (1, 3, 7):
            if len(df) <= day or df["turnover"].iloc[day - 1] < 5e6:
                continue
            for hold in (7, 30):
                for name, sign in (("short", -1), ("long", 1)):
                    key = f"day{day}_hold{hold}_{name}"
                    configs.setdefault(key, []).append(make_trades(df, np.array([day]), hold, sign, rates,
                                                                   item["symbol"]))
    return configs


# 2. BTC lag ------------------------------------------------------------------

def btc_lag(members: dict, months: dict) -> dict[str, list[pd.DataFrame]]:
    btc = members["BTC/USDT:USDT"][0]
    r_btc = btc.set_index("date")["close"].pct_change()
    sigma = r_btc.rolling(720).std()
    shock = r_btc[(r_btc.abs() > 2 * sigma)]
    configs: dict[str, list[pd.DataFrame]] = {}
    for pair, (df, rates, member) in members.items():
        if pair == "BTC/USDT:USDT":
            continue
        r = df["close"].pct_change()
        at = df["date"].isin(shock.index).to_numpy() & member
        idx = np.flatnonzero(at)
        if not len(idx):
            continue
        move = shock.reindex(df["date"].iloc[idx]).to_numpy()
        sign = np.sign(move)
        lagging = r.to_numpy()[idx] * sign < 0.5 * np.abs(move)
        for hold in (1, 3):
            configs.setdefault(f"all_h{hold}", []).append(make_trades(df, idx + 1, hold, sign, rates, pair))
            configs.setdefault(f"laggards_h{hold}", []).append(
                make_trades(df, idx[lagging] + 1, hold, sign[lagging], rates, pair))
    return configs


# 3. Time of day and funding settlements ---------------------------------------

def time_of_day(members: dict, months: dict) -> dict[str, list[pd.DataFrame]]:
    configs: dict[str, list[pd.DataFrame]] = {}
    for pair, (df, rates, member) in members.items():
        hour = df["date"].dt.hour.to_numpy()
        weekday = df["date"].dt.weekday.to_numpy()
        settle = np.isin(hour, SETTLEMENT_HOURS)
        pre = np.flatnonzero(np.isin(hour, [(h - 2) % 24 for h in SETTLEMENT_HOURS]) & member)
        post = np.flatnonzero(settle & member)
        rate_pre = last_rate(df, rates, df["date"].iloc[pre])
        rate_post = last_rate(df, rates, df["date"].iloc[post])
        rules = {
            "fund_pos_pre_short": (pre[rate_pre > 0.0001], -1),
            "fund_pos_post_long": (post[rate_post > 0.0001], 1),
            "fund_neg_pre_long": (pre[rate_pre < -0.0001], 1),
            "fund_neg_post_short": (post[rate_post < -0.0001], -1),
        }
        us = np.flatnonzero((hour == 13) & (weekday < 5) & member)
        asia = np.flatnonzero((hour == 0) & member)
        rules.update({"us_open_long": (us, 1), "us_open_short": (us, -1),
                      "asia_open_long": (asia, 1), "asia_open_short": (asia, -1)})
        for key, (idx, sign) in rules.items():
            configs.setdefault(key, []).append(make_trades(df, idx, 2, sign, rates, pair))
    return configs


# 4. Cascades -----------------------------------------------------------------

def cascades(members: dict, months: dict) -> dict[str, list[pd.DataFrame]]:
    configs: dict[str, list[pd.DataFrame]] = {}
    for pair, (df, rates, member) in members.items():
        r3 = df["close"].pct_change(3)
        z = (r3 - r3.rolling(500).mean()) / r3.rolling(500).std()
        heavy = df["volume"].rolling(3).sum() > 3 * 3 * df["volume"].rolling(720).mean()
        down = (z < -3) & heavy
        up = (z > 3) & heavy
        down_start = (down & ~down.shift(1, fill_value=False)).to_numpy() & member
        up_start = (up & ~up.shift(1, fill_value=False)).to_numpy() & member
        close_time = df["date"] + pd.Timedelta(hours=1)
        rate = last_rate(df, rates, close_time)
        d_idx, u_idx = np.flatnonzero(down_start), np.flatnonzero(up_start)
        fund_pos = d_idx[rate[d_idx] > 0]
        rules = {
            "dump_long_h6": (d_idx, 6, 1), "dump_long_h24": (d_idx, 24, 1),
            "pump_short_h6": (u_idx, 6, -1), "pump_short_h24": (u_idx, 24, -1),
            "dump_fundpos_long_h24": (fund_pos, 24, 1), "dump_short_h24": (d_idx, 24, -1),
        }
        for key, (idx, hold, sign) in rules.items():
            configs.setdefault(key, []).append(make_trades(df, idx + 1, hold, sign, rates, pair))
    return configs


# 5. Machine learning -----------------------------------------------------------

def ml_features(df: pd.DataFrame, rates: pd.Series, btc: pd.DataFrame) -> pd.DataFrame:
    import talib.abstract as ta

    close = df["close"]
    logret = np.log(close).diff()
    vol = logret.rolling(720).std()
    out = pd.DataFrame(index=df.index)
    for h in (1, 3, 6, 12, 24, 72):
        out[f"ret{h}"] = np.log(close / close.shift(h)) / (vol * math.sqrt(h))
    out["volume_ratio"] = df["volume"].rolling(24).mean() / df["volume"].rolling(720).mean()
    out["rsi14"] = ta.RSI(df, timeperiod=14)
    out["rsi2"] = ta.RSI(df, timeperiod=2)
    out["z20"] = (close - close.rolling(20).mean()) / close.rolling(20).std()
    bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
    out["pctb"] = (close - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"])
    out["adx"] = ta.ADX(df, timeperiod=14)
    vp = volume_profile(df, 720, 24)
    scale = close * vol
    for col in ("poc", "vah", "val"):
        out[f"to_{col}"] = (close - vp[col]) / scale
    out["funding"] = last_rate(df, rates, df["date"] + pd.Timedelta(hours=1))
    b = btc.set_index("date")["close"]
    for h in (1, 3, 24):
        out[f"btc{h}"] = (b / b.shift(h) - 1).reindex(df["date"]).to_numpy()
    out["hour"] = df["date"].dt.hour
    out["weekday"] = df["date"].dt.weekday
    opens = df["open"]
    out["target"] = opens.shift(-25) / opens.shift(-1) - 1
    out["date"] = df["date"]
    out["done"] = df["date"] + pd.Timedelta(hours=26)
    return out


def ml(members: dict, months: dict, last: pd.Timestamp) -> dict[str, list[pd.DataFrame]]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    btc = members["BTC/USDT:USDT"][0]
    frames, sources = [], {}
    for pair, (df, rates, member) in members.items():
        f = ml_features(df, rates, btc)
        f["pair"] = pair
        f["row"] = np.arange(len(df))
        frames.append(f[member])
        sources[pair] = (df, rates)
    data = pd.concat(frames, ignore_index=True)
    data = data[data["date"] < last]
    feature_cols = [c for c in data.columns if c not in ("target", "date", "done", "pair", "row")]
    train_pool = data[(data["date"].dt.hour % 6 == 0) & data["target"].notna()]
    decisions = data[(data["date"].dt.hour == 23) & (data["date"] >= pd.Timestamp("2021-07-01", tz="UTC"))]
    predictions = []
    for period, chunk in decisions.groupby(decisions["date"].dt.to_period("M")):
        begin = period.start_time.tz_localize("UTC")
        train = train_pool[train_pool["done"] <= begin]
        if len(train) < 5000:
            continue
        model = HistGradientBoostingClassifier(random_state=0)
        model.fit(train[feature_cols], (train["target"] > 0).astype(int))
        prob = model.predict_proba(chunk[feature_cols])[:, 1]
        predictions.append(chunk[["pair", "row"]].assign(prob=prob))
        print(f"ml {period} train={len(train)} decisions={len(chunk)}", flush=True)
    preds = pd.concat(predictions, ignore_index=True)
    configs: dict[str, list[pd.DataFrame]] = {}
    for threshold in (0.55, 0.60):
        key = f"p{int(threshold * 100)}"
        for pair, group in preds.groupby("pair"):
            df, rates = sources[pair]
            longs = group[group["prob"] > threshold]["row"].to_numpy() + 1
            shorts = group[group["prob"] < 1 - threshold]["row"].to_numpy() + 1
            idx = np.concatenate([longs, shorts])
            sign = np.concatenate([np.ones(len(longs)), -np.ones(len(shorts))])
            configs.setdefault(key, []).append(make_trades(df, idx, 24, sign, rates, pair))
    return configs


# 6. Analog longs ----------------------------------------------------------------

def analog_long(datadir: Path, members: dict, months: dict, last: pd.Timestamp) -> dict[str, list[pd.DataFrame]]:
    from research.analog import run

    trades = run(datadir, months, 24, 24, last)
    longs = trades[trades["direction"] == 1]
    configs: dict[str, list[pd.DataFrame]] = {"w24_h24_long": []}
    for pair, group in longs.groupby("pair"):
        df, rates, _ = members[pair]
        position = pd.Index(df["date"]).get_indexer(pd.DatetimeIndex(group["date"]))
        configs["w24_h24_long"].append(make_trades(df, position[position >= 0] + 1, 24, 1, rates, pair))
    return configs


# Evaluation ---------------------------------------------------------------------

def day_t(trades: pd.DataFrame) -> float:
    daily = trades.groupby(trades["exit"].dt.floor("D"))["net"].mean()
    if len(daily) < 3 or daily.std(ddof=1) == 0:
        return 0.0
    return float(daily.mean() / daily.std(ddof=1) * math.sqrt(len(daily)))


def window_stats(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    inside = trades[(trades["exit"] >= start) & (trades["exit"] < end)]
    booked = book(inside) if len(inside) else inside
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    daily = (booked.groupby(booked["exit"].dt.floor("D"))["net"].sum() * SLOT).reindex(days).fillna(0.0)
    std = daily.std(ddof=1)
    curve = daily.cumsum()
    return {
        "trades": int(len(inside)),
        "avg_net": float(inside["net"].mean()) if len(inside) else None,
        "t_daily": day_t(inside) if len(inside) else 0.0,
        "win_rate": float((inside["net"] > 0).mean()) if len(inside) else None,
        "booked": int(len(booked)),
        "return": float(daily.sum()),
        "sharpe": float(daily.mean() / std * math.sqrt(365)) if std > 0 else 0.0,
        "max_drawdown": float((curve - curve.cummax()).min()),
    }


def candidate(result: dict) -> bool:
    return all((result[w]["avg_net"] or 0) > 0 and result[w]["t_daily"] >= 2 and result[w]["return"] > 0
               for w in ("development", "validation"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Iteration 12 event families.")
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--holdout", help="configuration chosen in the earlier run")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    if args.family == "analog_long" and set(windows) != {HOLDOUT_LABEL}:
        raise SystemExit("analog_long was split after development and validation were seen; holdout only")
    if HOLDOUT_LABEL in windows and args.family != "analog_long":
        choice = json.loads(args.previous.read_text(encoding="utf-8")).get("holdout_choice")
        if not choice or args.holdout != choice:
            raise SystemExit(f"holdout is reserved for the protocol's choice: {choice}")
    last = max(end for _, end in windows.values())
    members = load_members(args.datadir, months) if args.family != "listings" else {}
    if args.family == "listings":
        configs = listings(args.datadir, months)
    elif args.family == "btc_lag":
        configs = btc_lag(members, months)
    elif args.family == "time":
        configs = time_of_day(members, months)
    elif args.family == "cascade":
        configs = cascades(members, months)
    elif args.family == "ml":
        configs = ml(members, months, last)
    else:
        configs = analog_long(args.datadir, members, months, last)
    if args.holdout:
        configs = {k: v for k, v in configs.items() if k == args.holdout}
    report: dict = {"family": args.family, "configs": {}}
    for key, parts in sorted(configs.items()):
        parts = [p for p in parts if len(p)]
        trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["entry", "exit", "net", "direction", "pair"])
        result = {w: window_stats(trades, *span) for w, span in windows.items()}
        report["configs"][key] = result
        print(key, " | ".join(f"{w[:4]} n={m['trades']} avg={100 * (m['avg_net'] or 0):+.3f}% t={m['t_daily']:+.1f} "
                              f"ret={m['return']:+.3f} sh={m['sharpe']:+.2f}" for w, m in result.items()), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = [(r["development"]["t_daily"], k) for k, r in report["configs"].items() if candidate(r)]
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
