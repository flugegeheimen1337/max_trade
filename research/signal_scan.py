"""Broad scan of candle patterns and indicator events with false-discovery control.

For every signal, timeframe and horizon the scan measures the forward return from
the next bar open, minus the pair's average forward return over the same window
(drift). Events inside one pair never overlap. Events at the same timestamp on
different pairs are averaged into one observation, because they are not
independent. P-values from those cluster means go through Benjamini-Hochberg.

Signals are found on one window and confirmed on another with the same sign.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.market_data import funding_rate, open_interest

HORIZONS = (4, 12, 24)


def _cross_up(a: pd.Series, b) -> pd.Series:
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return (a > b) & (a.shift(1) <= b.shift(1))


def _cross_down(a: pd.Series, b) -> pd.Series:
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return (a < b) & (a.shift(1) >= b.shift(1))


def indicator_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    import talib.abstract as ta

    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out: dict[str, pd.Series] = {}
    rsi = ta.RSI(df, timeperiod=14)
    out["rsi_cross_below_30"] = _cross_down(rsi, 30)
    out["rsi_cross_above_30"] = _cross_up(rsi, 30)
    out["rsi_cross_above_70"] = _cross_up(rsi, 70)
    out["rsi_cross_below_70"] = _cross_down(rsi, 70)
    macd = ta.MACD(df)
    out["macd_cross_up"] = _cross_up(macd["macd"], macd["macdsignal"])
    out["macd_cross_down"] = _cross_down(macd["macd"], macd["macdsignal"])
    out["macd_zero_up"] = _cross_up(macd["macd"], 0)
    out["macd_zero_down"] = _cross_down(macd["macd"], 0)
    stoch = ta.STOCH(df)
    out["stoch_cross_up_oversold"] = _cross_up(stoch["slowk"], stoch["slowd"]) & (stoch["slowk"] < 20)
    out["stoch_cross_down_overbought"] = _cross_down(stoch["slowk"], stoch["slowd"]) & (stoch["slowk"] > 80)
    cci = ta.CCI(df, timeperiod=20)
    out["cci_cross_above_100"] = _cross_up(cci, 100)
    out["cci_cross_below_minus100"] = _cross_down(cci, -100)
    mfi = ta.MFI(df, timeperiod=14)
    out["mfi_below_20"] = _cross_down(mfi, 20)
    out["mfi_above_80"] = _cross_up(mfi, 80)
    willr = ta.WILLR(df, timeperiod=14)
    out["willr_cross_above_minus80"] = _cross_up(willr, -80)
    out["willr_cross_below_minus20"] = _cross_down(willr, -20)
    bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
    out["bb_close_below_lower"] = _cross_down(close, bb["lowerband"])
    out["bb_close_above_upper"] = _cross_up(close, bb["upperband"])
    out["bb_reenter_from_below"] = _cross_up(close, bb["lowerband"])
    out["bb_reenter_from_above"] = _cross_down(close, bb["upperband"])
    width = (bb["upperband"] - bb["lowerband"]) / bb["middleband"]
    squeeze = width.shift(1) <= width.rolling(120).quantile(0.1).shift(1)
    out["squeeze_break_up"] = squeeze & (close > bb["upperband"])
    out["squeeze_break_down"] = squeeze & (close < bb["lowerband"])
    ema20, ema50, ema200 = (ta.EMA(df, timeperiod=n) for n in (20, 50, 200))
    out["ema20_cross_up_ema50"] = _cross_up(ema20, ema50)
    out["ema20_cross_down_ema50"] = _cross_down(ema20, ema50)
    out["golden_cross_50_200"] = _cross_up(ema50, ema200)
    out["death_cross_50_200"] = _cross_down(ema50, ema200)
    out["close_cross_up_ema200"] = _cross_up(close, ema200)
    out["close_cross_down_ema200"] = _cross_down(close, ema200)
    atr = ta.ATR(df, timeperiod=14)
    keltner_mid = ta.EMA(df, timeperiod=20)
    out["keltner_break_up"] = _cross_up(close, keltner_mid + 2 * atr)
    out["keltner_break_down"] = _cross_down(close, keltner_mid - 2 * atr)
    adx = ta.ADX(df, timeperiod=14)
    plus, minus = ta.PLUS_DI(df, timeperiod=14), ta.MINUS_DI(df, timeperiod=14)
    out["di_cross_up_adx25"] = _cross_up(plus, minus) & (adx > 25)
    out["di_cross_down_adx25"] = _cross_down(plus, minus) & (adx > 25)
    for n in (20, 55):
        out[f"donchian{n}_break_up"] = close > high.rolling(n).max().shift(1)
        out[f"donchian{n}_break_down"] = close < low.rolling(n).min().shift(1)
    hl2 = (high + low) / 2
    upper, lower = hl2 + 3 * atr, hl2 - 3 * atr
    trend = pd.Series(np.where(close > upper.shift(1), 1, np.where(close < lower.shift(1), -1, np.nan)),
                      index=df.index).ffill()
    out["supertrend_flip_up"] = (trend == 1) & (trend.shift(1) == -1)
    out["supertrend_flip_down"] = (trend == -1) & (trend.shift(1) == 1)
    rel_volume = volume / volume.rolling(50).mean().shift(1)
    body = close - df["open"]
    out["volume_spike_green"] = (rel_volume > 3) & (body > 0)
    out["volume_spike_red"] = (rel_volume > 3) & (body < 0)
    roc = close.pct_change(12)
    roc_z = (roc - roc.rolling(500).mean()) / roc.rolling(500).std()
    out["roc12_z_above_2"] = _cross_up(roc_z, 2)
    out["roc12_z_below_minus2"] = _cross_down(roc_z, -2)
    up = (close > close.shift(1)).astype(int)
    down = (close < close.shift(1)).astype(int)
    out["five_up_closes"] = up.rolling(5).sum() == 5
    out["five_down_closes"] = down.rolling(5).sum() == 5
    typical = (high + low + close) / 3
    vwap = (typical * volume).rolling(96).sum() / volume.rolling(96).sum()
    dev = (close - vwap) / close.rolling(96).std()
    out["vwap_dev_below_minus2"] = _cross_down(dev, -2)
    out["vwap_dev_above_2"] = _cross_up(dev, 2)
    return out


def candle_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    import talib

    out: dict[str, pd.Series] = {}
    args = [df[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close")]
    for name in talib.get_function_groups()["Pattern Recognition"]:
        values = pd.Series(getattr(talib, name)(*args), index=df.index)
        label = name.removeprefix("CDL").lower()
        if (values > 0).any():
            out[f"cdl_{label}_bull"] = values > 0
        if (values < 0).any():
            out[f"cdl_{label}_bear"] = values < 0
    return out


def value_area(volume_by_bin: np.ndarray, share: float = 0.7) -> tuple[int, int, int]:
    """POC bin and the low/high bins of the value area grown from it."""
    poc = int(np.argmax(volume_by_bin))
    low = high = poc
    total = volume_by_bin.sum()
    covered = volume_by_bin[poc]
    while covered < share * total and (low > 0 or high < len(volume_by_bin) - 1):
        below = volume_by_bin[low - 1] if low > 0 else -1.0
        above = volume_by_bin[high + 1] if high < len(volume_by_bin) - 1 else -1.0
        if above >= below:
            high += 1
            covered += above
        else:
            low -= 1
            covered += below
    return poc, low, high


def volume_profile(df: pd.DataFrame, window: int, step: int, bins: int = 50) -> pd.DataFrame:
    """POC, VAH and VAL from bars strictly before each recompute, carried until the next one."""
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    typical = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy(float)
    volume = df["volume"].to_numpy(float)
    levels = np.full((len(df), 3), np.nan)
    for i in range(window, len(df), step):
        lo, hi = low[i - window:i].min(), high[i - window:i].max()
        if not hi > lo or volume[i - window:i].sum() <= 0:
            continue
        edges = np.linspace(lo, hi, bins + 1)
        hist, _ = np.histogram(typical[i - window:i], bins=edges, weights=volume[i - window:i])
        poc, a, b = value_area(hist)
        centers = (edges[:-1] + edges[1:]) / 2
        levels[i:i + step] = (centers[poc], edges[b + 1], edges[a])
    return pd.DataFrame(levels, index=df.index, columns=["poc", "vah", "val"])


def level_signals(df: pd.DataFrame, datadir: Path, pair: str, bars_per_day: int) -> dict[str, pd.Series]:
    import talib.abstract as ta

    close, high, low = df["close"], df["high"], df["low"]
    window = (90 if bars_per_day == 1 else 30) * bars_per_day
    vp = volume_profile(df, window, bars_per_day)
    rsi = ta.RSI(df, timeperiod=14)
    out: dict[str, pd.Series] = {}
    out["vp_break_above_vah"] = _cross_up(close, vp["vah"])
    out["vp_break_below_val"] = _cross_down(close, vp["val"])
    out["vp_reject_vah"] = (high > vp["vah"]) & (close < vp["vah"]) & (close.shift(1) < vp["vah"])
    out["vp_reject_val"] = (low < vp["val"]) & (close > vp["val"]) & (close.shift(1) > vp["val"])
    out["vp_cross_up_poc"] = _cross_up(close, vp["poc"])
    out["vp_cross_down_poc"] = _cross_down(close, vp["poc"])
    out["vp_reject_vah_rsi70"] = out["vp_reject_vah"] & (rsi > 70)
    out["vp_reject_val_rsi30"] = out["vp_reject_val"] & (rsi < 30)
    rsi2 = ta.RSI(df, timeperiod=2)
    out["rsi2_below_5"] = _cross_down(rsi2, 5)
    out["rsi2_above_95"] = _cross_up(rsi2, 95)
    out["rsi14_below_20"] = _cross_down(rsi, 20)
    out["rsi14_above_80"] = _cross_up(rsi, 80)
    z = (close - close.rolling(20).mean()) / close.rolling(20).std()
    out["zscore20_below_minus2_5"] = _cross_down(z, -2.5)
    out["zscore20_above_2_5"] = _cross_up(z, 2.5)
    bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
    pctb = (close - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"])
    adx = ta.ADX(df, timeperiod=14)
    out["pctb_below_0_range"] = _cross_down(pctb, 0) & (adx < 20)
    out["pctb_above_1_range"] = _cross_up(pctb, 1) & (adx < 20)
    move = close.pct_change(3)
    move_z = (move - move.rolling(500).mean()) / move.rolling(500).std()
    out["move3_z_below_minus3"] = _cross_down(move_z, -3)
    out["move3_z_above_3"] = _cross_up(move_z, 3)
    rate = funding_rate(df, datadir, pair)
    if rate.notna().any():
        out["funding_hot_rsi70"] = (rate > 0.0005) & _cross_up(rsi, 70)
        out["funding_cold_rsi30"] = (rate < -0.0005) & _cross_down(rsi, 30)
    return out


def market_signals(df: pd.DataFrame, datadir: Path, oi_dir: Path, pair: str, bars_per_day: int) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    rate = funding_rate(df, datadir, pair)
    if rate.notna().any():
        window = 30 * bars_per_day
        z = (rate - rate.rolling(window).mean()) / rate.rolling(window).std()
        out["funding_z_above_2"] = _cross_up(z, 2)
        out["funding_z_below_minus2"] = _cross_down(z, -2)
    oi = open_interest(df, oi_dir, pair)
    if oi.notna().any():
        change = oi / oi.shift(bars_per_day) - 1
        price = df["close"].pct_change(bars_per_day)
        out["oi_up10_price_up"] = _cross_up(change, 0.10) & (price > 0)
        out["oi_up10_price_down"] = _cross_up(change, 0.10) & (price < 0)
        out["oi_down10_price_up"] = _cross_down(change, -0.10) & (price > 0)
        out["oi_down10_price_down"] = _cross_down(change, -0.10) & (price < 0)
    return out


def non_overlapping(positions: np.ndarray, horizon: int) -> np.ndarray:
    keep = []
    last = -10**9
    for pos in positions:
        if pos - last >= horizon:
            keep.append(pos)
            last = pos
    return np.array(keep, dtype=int)


def collect(df: pd.DataFrame, signals: dict[str, pd.Series], pair: str, timeframe: str) -> pd.DataFrame:
    frames = []
    opens = df["open"].to_numpy()
    dates = df["date"].to_numpy()
    for horizon in HORIZONS:
        entry = np.roll(opens, -1)
        exit_ = np.roll(opens, -1 - horizon)
        forward = exit_ / entry - 1
        forward[-1 - horizon:] = np.nan
        drift = np.nanmean(forward)
        for name, mask in signals.items():
            positions = np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool) & ~np.isnan(forward))
            keep = non_overlapping(positions, horizon)
            if len(keep):
                frames.append(pd.DataFrame({
                    "signal": name, "timeframe": timeframe, "horizon": horizon, "pair": pair,
                    "date": dates[keep], "excess": forward[keep] - drift, "gross": forward[keep],
                }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bh_reject(pvalues: np.ndarray, q: float) -> np.ndarray:
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    thresholds = q * (np.arange(1, len(ranked) + 1) / len(ranked))
    passed = ranked <= thresholds
    cutoff = np.flatnonzero(passed).max() if passed.any() else -1
    result = np.zeros(len(pvalues), dtype=bool)
    if cutoff >= 0:
        result[order[: cutoff + 1]] = True
    return result


def summarise(events: pd.DataFrame, fee: float) -> pd.DataFrame:
    counts = events.groupby(["signal", "timeframe", "horizon"]).size()
    clustered = events.groupby(["signal", "timeframe", "horizon", "date"]).agg(
        excess=("excess", "mean"), gross=("gross", "mean"), pairs=("pair", "nunique")).reset_index()
    stats = []
    for (signal, timeframe, horizon), group in clustered.groupby(["signal", "timeframe", "horizon"]):
        n = len(group)
        if n < 30:
            continue
        mean = group["excess"].mean()
        sd = group["excess"].std(ddof=1)
        t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
        p = math.erfc(abs(t) / math.sqrt(2))
        direction = 1 if mean > 0 else -1
        stats.append({
            "signal": signal, "timeframe": timeframe, "horizon": int(horizon), "clusters": n,
            "events": int(counts[(signal, timeframe, horizon)]),
            "mean_excess": mean, "mean_gross": group["gross"].mean(), "t": t, "p": p,
            "direction": "long" if direction > 0 else "short",
            "net_after_fee": direction * group["gross"].mean() - 2 * fee,
        })
    return pd.DataFrame(stats)


def scan_window(args, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for timeframe in args.timeframes:
        minutes = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}[timeframe]
        min_rows = 300 if timeframe == "1d" else 800
        for pair in args.pairs:
            name = pair.replace("/", "_").replace(":", "_")
            path = args.datadir / "futures" / f"{name}-{timeframe}-futures.feather"
            if not path.exists():
                continue
            df = pd.read_feather(path)
            warm = start - pd.Timedelta(minutes=minutes * 600)
            df = df[(df["date"] >= warm) & (df["date"] < end)].reset_index(drop=True)
            if len(df) < min_rows:
                continue
            signals = {**candle_signals(df), **indicator_signals(df),
                       **market_signals(df, args.datadir, args.oi_dir, pair, 1440 // minutes)}
            if args.levels:
                signals.update(level_signals(df, args.datadir, pair, 1440 // minutes))
            inside = (df["date"] >= start).to_numpy()
            if args.universe_months is not None:
                months = df["date"].dt.strftime("%Y-%m")
                member = months.map(lambda m: pair in args.universe_months.get(m, ())).to_numpy(dtype=bool)
                inside = inside & member
                if not inside.any():
                    continue
            signals = {k: v & inside for k, v in signals.items()}
            events = collect(df, signals, pair, timeframe)
            for column in ("signal", "timeframe", "pair"):
                if len(events):
                    events[column] = events[column].astype("category")
            frames.append(events)
            print(f"{start.date()} {timeframe} {pair} events={len(events)}", flush=True)
    events = pd.concat(frames, ignore_index=True)
    for column in ("signal", "timeframe", "pair"):
        events[column] = events[column].astype(str)
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Signal scan with discovery and confirmation windows.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--oi-dir", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--timeframes", nargs="+", required=True)
    parser.add_argument("--discovery", required=True, help="YYYYMMDD-YYYYMMDD")
    parser.add_argument("--confirmation", required=True, help="YYYYMMDD-YYYYMMDD")
    parser.add_argument("--fee", type=float, required=True)
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--universe", type=Path, help="count events only while the pair is in its month's set")
    parser.add_argument("--levels", action="store_true", help="add volume-profile and overbought/oversold events")
    args = parser.parse_args(argv)
    args.universe_months = None
    if args.universe:
        months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
        args.universe_months = {month: set(pairs) for month, pairs in months.items()}
    windows = {}
    for label, value in (("discovery", args.discovery), ("confirmation", args.confirmation)):
        a, b = value.split("-")
        windows[label] = (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
    discovery = summarise(scan_window(args, *windows["discovery"]), args.fee)
    discovery["fdr_pass"] = bh_reject(discovery["p"].to_numpy(), args.fdr)
    discovery["economic"] = discovery["net_after_fee"] > 0
    candidates = discovery[discovery["fdr_pass"] & discovery["economic"]]
    confirmation = summarise(scan_window(args, *windows["confirmation"]), args.fee)
    merged = candidates.merge(confirmation, on=["signal", "timeframe", "horizon"], how="left",
                              suffixes=("", "_conf"))
    merged["confirmed"] = (
        (merged["direction"] == merged["direction_conf"])
        & (merged["p_conf"] < 0.05)
        & (merged["net_after_fee_conf"] > 0)
    )
    payload = {
        "discovery": args.discovery, "confirmation": args.confirmation, "fee": args.fee, "fdr": args.fdr,
        "tests": int(len(discovery)), "fdr_pass": int(discovery["fdr_pass"].sum()),
        "fdr_and_economic": int(len(candidates)), "confirmed": int(merged["confirmed"].sum()),
        "candidates": json.loads(merged.to_json(orient="records")),
        "discovery_all": json.loads(discovery.to_json(orient="records")),
        "confirmation_all": json.loads(confirmation.to_json(orient="records")),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("tests", "fdr_pass", "fdr_and_economic", "confirmed")}))
    cols = ["signal", "timeframe", "horizon", "direction", "clusters", "mean_excess", "net_after_fee",
            "direction_conf", "mean_excess_conf", "net_after_fee_conf", "p_conf", "confirmed"]
    if len(merged):
        print(merged[cols].sort_values("net_after_fee", ascending=False).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
