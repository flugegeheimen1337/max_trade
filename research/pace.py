"""10–50 trades a day, long and short, leverage capped at 10 (docs/futures-iteration-17-protocol.md)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.bybit_history import resample
from research.events import FEE, funding_between
from research.intraday import atr
from research.portfolio import HOLDOUT_LABEL, parse_windows

MAKER = 0.0002
MARGIN = 0.05
LEVERAGE = 10.0
MAX_NOTIONAL = 10.0
DAILY_CAP = 50
LIQUIDATION = 1 / LEVERAGE - 0.005
REWARD = 2.0
MAX_BARS = 24
SETUPS = ("rsi", "range")
TIMEFRAMES = ("5m", "15m", "1h", "4h")
BAR = {"5m": pd.Timedelta(minutes=5), "15m": pd.Timedelta(minutes=15),
       "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def signal_frames(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Signal bar, direction and stop distance in price. Known at that bar's close."""
    close = df["close"]
    value = rsi(close)
    width = atr(df)
    long_rsi = (value < 30) & (value.shift(1) >= 30)
    short_rsi = (value > 70) & (value.shift(1) <= 70)
    span = df["high"].rolling(20).max() - df["low"].rolling(20).min()
    box = span / close
    tight = box.shift(1) < box.shift(1).rolling(100).median()
    upper, lower = df["high"].rolling(20).max().shift(1), df["low"].rolling(20).min().shift(1)
    long_range = tight & (close > upper) & (close.shift(1) <= upper)
    short_range = tight & (close < lower) & (close.shift(1) >= lower)
    range_stop = pd.concat([(close - lower).abs(), (upper - close).abs()], axis=1).max(axis=1)
    out = {}
    for name, long_, short, distance in (
        ("rsi", long_rsi, short_rsi, pd.Series(1.5 * width, index=df.index)),
        ("range", long_range, short_range, range_stop),
    ):
        long_idx = np.flatnonzero(long_.fillna(False).to_numpy())
        short_idx = np.flatnonzero(short.fillna(False).to_numpy())
        idx = np.concatenate([long_idx, short_idx])
        sign = np.concatenate([np.ones(len(long_idx)), -np.ones(len(short_idx))])
        dist = np.concatenate([distance.to_numpy(float)[long_idx], distance.to_numpy(float)[short_idx]])
        out[name] = (idx, sign, dist)
    return out


def build_trades(df: pd.DataFrame, idx: np.ndarray, sign: np.ndarray, distance: np.ndarray,
                 rates: pd.Series, pair: str, bar: pd.Timedelta,
                 tp_frac: float | None = None, sl_frac: float | None = None) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["entry", "exit", "net", "move", "risk", "pair"])
    if not len(idx):
        return empty
    order = np.argsort(idx, kind="stable")
    idx, sign, distance = idx[order], sign[order], distance[order]
    opens, highs, lows = (df[c].to_numpy(float) for c in ("open", "high", "low"))
    dates = pd.DatetimeIndex(df["date"])
    rows, free_from = [], -1
    for signal, direction, dist in zip(idx, sign, distance):
        entry_bar = int(signal) + 1
        if entry_bar < free_from or entry_bar >= len(df) - 1 or not dist > 0:
            continue
        entry = opens[entry_bar]
        if sl_frac is not None and tp_frac is not None:
            dist = sl_frac * entry
            target = entry + direction * tp_frac * entry
        else:
            target = entry + REWARD * direction * dist
        stop = entry - direction * dist
        end = min(entry_bar + MAX_BARS, len(df) - 1)
        hi, lo = highs[entry_bar:end], lows[entry_bar:end]
        stop_hit = lo <= stop if direction > 0 else hi >= stop
        target_hit = hi >= target if direction > 0 else lo <= target
        first_stop = int(np.argmax(stop_hit)) if stop_hit.any() else None
        first_target = int(np.argmax(target_hit)) if target_hit.any() else None
        if first_stop is not None and (first_target is None or first_stop <= first_target):
            k = first_stop
            gap = opens[entry_bar + k]
            price = min(stop, gap) if direction > 0 else max(stop, gap)
            exit_bar, exit_time = entry_bar + k + 1, dates[entry_bar + k] + bar
        elif first_target is not None:
            k = first_target
            price, exit_bar, exit_time = target, entry_bar + k + 1, dates[entry_bar + k] + bar
        else:
            price, exit_bar, exit_time = opens[end], end, dates[end]
        rows.append((dates[entry_bar], exit_time, float(direction), float(direction * (price / entry - 1)),
                     float(dist / entry)))
        free_from = exit_bar
    if not rows:
        return empty
    out = pd.DataFrame(rows, columns=["entry", "exit", "side", "move", "risk"])
    paid = funding_between(rates, pd.DatetimeIndex(out["entry"]), pd.DatetimeIndex(out["exit"]))
    out["net"] = out["move"] - out["side"] * paid - 2 * FEE
    out["pair"] = pair
    return out.drop(columns="side")


def account(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, cap: int | None,
            equity0: float = 1000.0, margin: float = MARGIN) -> dict:
    """One book. `cap` is the maximum number of new trades in a UTC day; None means no daily cap."""
    inside = trades[(trades["entry"] >= start) & (trades["entry"] < end)].sort_values(["entry", "pair"])
    days = max((end - start).days, 1)
    blank = {"trades": 0, "per_day": 0.0, "avg_net": None, "avg_net_maker": None, "return": 0.0,
             "max_drawdown": 0.0, "liquidations": 0, "t_daily": 0.0, "positive_days": None, "final": equity0}
    if not len(inside):
        return blank
    equity = equity0
    open_trades: list[tuple[pd.Timestamp, float, float]] = []
    taken = liquidations = 0
    realized: list[float] = []
    maker: list[float] = []
    day_count: dict[pd.Timestamp, int] = {}
    marks: list[tuple[pd.Timestamp, float]] = []

    def settle(until: pd.Timestamp) -> None:
        nonlocal equity
        open_trades.sort(key=lambda item: item[0])
        still = []
        for exit_time, pnl, notional in open_trades:
            if exit_time <= until:
                equity += pnl
                marks.append((exit_time, equity))
            else:
                still.append((exit_time, pnl, notional))
        open_trades[:] = still

    for row in inside.itertuples(index=False):
        settle(row.entry)
        if equity <= 0:
            break
        day = row.entry.floor("D")
        if cap is not None and day_count.get(day, 0) >= cap:
            continue
        notional = margin * equity * LEVERAGE
        used = sum(item[2] for item in open_trades)
        if notional <= 0 or used + notional > MAX_NOTIONAL * equity:
            continue
        day_count[day] = day_count.get(day, 0) + 1
        taken += 1
        if row.risk >= LIQUIDATION or row.move <= -LIQUIDATION:
            pnl = -(notional / LEVERAGE) - notional * FEE
            liquidations += 1
            realized.append(pnl / notional)
            maker.append(pnl / notional)
        else:
            pnl = notional * float(row.net)
            realized.append(float(row.net))
            maker.append(float(row.net + FEE - MAKER))
        open_trades.append((row.exit, pnl, notional))
    settle(pd.Timestamp.max.tz_localize("UTC"))
    curve = pd.Series([mark for _, mark in marks], index=pd.DatetimeIndex([when for when, _ in marks]))
    calendar = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    daily = (curve.groupby(curve.index.floor("D")).last().reindex(calendar).ffill().fillna(equity0)
             if len(curve) else pd.Series(equity0, index=calendar))
    change = daily.diff().fillna(daily.iloc[0] - equity0)
    std = change.std(ddof=1)
    return {
        "trades": taken, "per_day": taken / days,
        "avg_net": float(np.mean(realized)) if realized else None,
        "avg_net_maker": float(np.mean(maker)) if maker else None,
        "return": float(equity / equity0 - 1), "final": float(max(equity, 0.0)),
        "max_drawdown": float((curve / curve.cummax() - 1).min()) if len(curve) else 0.0,
        "liquidations": liquidations,
        "t_daily": float(change.mean() / std * math.sqrt(len(change))) if len(change) > 2 and std > 0 else 0.0,
        "positive_days": float((change[change != 0] > 0).mean()) if (change != 0).any() else None,
    }


def _frame(path: Path, timeframe: str) -> pd.DataFrame | None:
    if timeframe == "5m":
        df = pd.read_feather(path)
    elif timeframe == "15m":
        df = resample(pd.read_feather(path), "15min")
    else:
        df = pd.read_feather(path)
    df = df.reset_index(drop=True)
    return df if len(df) >= 150 else None


def pair_trades(df: pd.DataFrame, rates: pd.Series, pair: str, member: np.ndarray, timeframe: str) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (idx, sign, dist) in signal_frames(df).items():
        keep = member[idx] if len(idx) else np.array([], dtype=bool)
        out[f"{timeframe}_{name}"] = build_trades(df, idx[keep], sign[keep], dist[keep], rates, pair, BAR[timeframe])
    return out


def _passes(row: dict) -> bool:
    return (row["trades"] > 0 and (row["avg_net"] or 0) > 0 and row["return"] > 0 and row["t_daily"] >= 2
            and 10 <= row["per_day"] <= 50 and row["liquidations"] * 20 <= row["trades"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="High-pace long/short book, leverage capped at 10.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--holdout")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    if HOLDOUT_LABEL in windows:
        choice = json.loads(args.previous.read_text(encoding="utf-8")).get("holdout_choice")
        if not choice or args.holdout != choice:
            raise SystemExit(f"holdout is reserved for the protocol's choice: {choice}")
    wanted = (args.holdout,) if args.holdout else None
    books: dict[str, list[pd.DataFrame]] = {}
    intraday = sorted((args.datadir / "intraday").glob("*-5m-futures.feather"))
    hourly = sorted((args.datadir / "futures").glob("*-1h-futures.feather"))
    stems = {path.name.split("-")[0] for path in intraday} | {path.name.split("-")[0] for path in hourly}
    for n, stem in enumerate(sorted(stems), 1):
        pair = stem.replace("_USDT_USDT", "/USDT:USDT")
        rate_path = args.datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        sources = [("5m", args.datadir / "intraday" / f"{stem}-5m-futures.feather"),
                   ("15m", args.datadir / "intraday" / f"{stem}-5m-futures.feather"),
                   ("1h", args.datadir / "futures" / f"{stem}-1h-futures.feather"),
                   ("4h", args.datadir / "futures" / f"{stem}-4h-futures.feather")]
        for timeframe, path in sources:
            if wanted and not any(key.startswith(timeframe) for key in wanted):
                continue
            if not path.exists():
                continue
            df = _frame(path, timeframe)
            if df is None:
                continue
            member = df["date"].dt.strftime("%Y-%m").map(lambda month: pair in months.get(month, ())).to_numpy(bool)
            for key, trades in pair_trades(df, rates, pair, member, timeframe).items():
                if wanted and key not in wanted:
                    continue
                if len(trades):
                    books.setdefault(key, []).append(trades)
        if n % 40 == 0:
            print(f"pairs {n}/{len(stems)}", flush=True)
    report: dict = {"configs": {}}
    for key, parts in sorted(books.items()):
        trades = pd.concat(parts, ignore_index=True)
        result = {}
        for label, span in windows.items():
            result[f"{label}_cap"] = account(trades, *span, DAILY_CAP)
            result[f"{label}_open"] = account(trades, *span, None)
        report["configs"][key] = result
        bits = []
        for label in windows:
            row = result[f"{label}_cap"]
            bits.append(f"{label[:4]} n={row['trades']} /day={row['per_day']:.1f} "
                        f"net={row['avg_net'] or 0:+.3%} t={row['t_daily']:+.1f} ret={row['return']:+.0%} "
                        f"liq={row['liquidations']}")
        print(key, " | ".join(bits), flush=True)
    if HOLDOUT_LABEL not in windows:
        passing = []
        for key, result in report["configs"].items():
            if _passes(result["discovery_cap"]) and _passes(result["validation_cap"]):
                passing.append((result["discovery_cap"]["t_daily"], key))
        report["holdout_choice"] = max(passing)[1] if passing else None
        print("holdout_choice", report["holdout_choice"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
