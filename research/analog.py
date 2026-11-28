"""Nearest-neighbour analog forecasts on 1h candles (iteration 11 protocol).

The pattern is the last W hourly returns divided by the coin's hourly volatility
over the previous 720 hours. For each month the library holds every member
pattern whose outcome ended before the month began; each query takes the mean
outcome of its 100 nearest library patterns.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.portfolio import HOLDOUT_LABEL, parse_windows

NEIGHBOURS = 100
LIBRARY_STEP = 3
VOL_HOURS = 720
FEE = 0.0011
AGREEMENT = 0.6
START = pd.Timestamp("2021-07-01", tz="UTC")


def features(df: pd.DataFrame, window: int, horizon: int) -> pd.DataFrame:
    """Pattern, outcome and volatility for each bar; bar t decides at its close."""
    ret = np.log(df["close"]).diff()
    vol = ret.rolling(VOL_HOURS).std()
    opens = df["open"]
    outcome = opens.shift(-1 - horizon) / opens.shift(-1) - 1
    cols = {f"x{i}": ret.shift(i) / vol for i in range(window)}
    out = pd.DataFrame(cols)
    out["vol"] = vol
    out["outcome"] = outcome
    out["outcome_vol"] = outcome / vol
    out["date"] = df["date"]
    out["done"] = df["date"] + pd.Timedelta(hours=horizon + 1)
    return out.dropna(subset=[*cols, "vol"])


def nearest(library: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    lib_sq = (library ** 2).sum(axis=1)
    picks = []
    for start in range(0, len(queries), 256):
        q = queries[start:start + 256]
        dist = lib_sq[None, :] - 2 * q @ library.T
        picks.append(np.argpartition(dist, k, axis=1)[:, :k].copy())
    return np.vstack(picks) if picks else np.empty((0, k), dtype=int)


def run(datadir: Path, months: dict, window: int, horizon: int, last: pd.Timestamp) -> pd.DataFrame:
    xcols = [f"x{i}" for i in range(window)]
    frames = []
    for pair in sorted({p for members in months.values() for p in members}):
        stem = pair.replace("/", "_").replace(":", "_")
        path = datadir / "futures" / f"{stem}-1h-futures.feather"
        if not path.exists():
            continue
        f = features(pd.read_feather(path), window, horizon)
        member = f["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
        frames.append(f[member].assign(pair=pair))
    data = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    data = data[data["date"] < last]
    hour = data["date"].dt.hour.to_numpy() + data["date"].dt.dayofyear.to_numpy() * 24
    library_rows = data[(hour % LIBRARY_STEP == 0) & data["outcome_vol"].notna()]
    query_rows = data[(hour % horizon == 0) & data["outcome"].notna() & (data["date"] >= START)]
    trades = []
    for month_start, queries in query_rows.groupby(query_rows["date"].dt.to_period("M")):
        begin = month_start.start_time.tz_localize("UTC")
        lib = library_rows[library_rows["done"] <= begin]
        if len(lib) < 10 * NEIGHBOURS:
            continue
        idx = nearest(lib[xcols].to_numpy(np.float32), queries[xcols].to_numpy(np.float32), NEIGHBOURS)
        outcomes = lib["outcome_vol"].to_numpy()[idx]
        mean = outcomes.mean(axis=1)
        agree = (np.sign(outcomes) == np.sign(mean)[:, None]).mean(axis=1)
        forecast = mean * queries["vol"].to_numpy()
        take = (np.abs(forecast) > FEE) & (agree >= AGREEMENT)
        chosen = queries[take]
        direction = np.sign(forecast[take])
        trades.append(pd.DataFrame({
            "date": chosen["date"].to_numpy(), "pair": chosen["pair"].to_numpy(), "direction": direction,
            "forecast": forecast[take], "net": direction * chosen["outcome"].to_numpy() - FEE,
        }))
        trades.append(pd.DataFrame({"date": queries["date"].to_numpy(), "pair": queries["pair"].to_numpy(),
                                    "direction": 0.0, "forecast": 0.0, "net": queries["outcome"].to_numpy()}))
        print(f"{month_start} library={len(lib)} queries={len(queries)} trades={int(take.sum())}", flush=True)
    return pd.concat(trades, ignore_index=True)


def day_t(values: pd.Series, dates: pd.Series) -> float:
    daily = values.groupby(dates.dt.floor("D")).mean()
    if len(daily) < 3 or daily.std(ddof=1) == 0:
        return 0.0
    return float(daily.mean() / daily.std(ddof=1) * math.sqrt(len(daily)))


def stats(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    inside = trades[(trades["date"] >= start) & (trades["date"] < end)]
    taken = inside[inside["direction"] != 0]
    universe = inside[inside["direction"] == 0]
    out = {"trades": int(len(taken)),
           "avg_net": float(taken["net"].mean()) if len(taken) else None,
           "t_daily": day_t(taken["net"], taken["date"]) if len(taken) else 0.0,
           "always_long_net": float(universe["net"].mean() - FEE) if len(universe) else None,
           "always_short_net": float(-universe["net"].mean() - FEE) if len(universe) else None}
    for name, sign in (("long", 1), ("short", -1)):
        side = taken[taken["direction"] == sign]
        out[name] = {"trades": int(len(side)), "avg_net": float(side["net"].mean()) if len(side) else None}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analog (kNN) forecast test.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--configs", nargs="+", default=["3x3", "3x12", "24x12", "24x24"])
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    if HOLDOUT_LABEL in windows:
        choice = json.loads(args.previous.read_text(encoding="utf-8")).get("holdout_choice")
        if args.configs != [choice]:
            raise SystemExit(f"holdout is reserved for the protocol's choice: {choice}")
    last = max(end for _, end in windows.values())
    report: dict = {"configs": {}}
    for config in args.configs:
        window, horizon = (int(v) for v in config.split("x"))
        trades = run(args.datadir, months, window, horizon, last)
        report["configs"][config] = {w: stats(trades, *span) for w, span in windows.items()}
        for w, m in report["configs"][config].items():
            print(config, w, json.dumps({k: m[k] for k in ("trades", "avg_net", "t_daily", "always_long_net")}), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = [(r["development"]["t_daily"], c) for c, r in report["configs"].items()
                   if all((r[w]["avg_net"] or 0) > 0 and r[w]["t_daily"] >= 2 for w in ("development", "validation"))]
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
