"""Position size and leverage for selected signals (docs/futures-iteration-14-protocol.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.events import FEE, funding_between
from research.portfolio import parse_windows
from research.signal_scan import indicator_signals, level_signals, non_overlapping

MAINTENANCE = 0.005
HOLDOUT_OPEN = {"vah_1h_long"}
FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)
LEVERAGES = (1, 2, 3, 5, 10, 20)
SIGNALS = {
    "vah_1h_long": ("1h", "vp_reject_vah", 24, 1),
    "squeeze_4h_short": ("4h", "squeeze_break_down", 4, -1),
}


def signal_trades(datadir: Path, months: dict, name: str) -> pd.DataFrame:
    """Unlevered trades with their worst excursion against the position."""
    timeframe, signal, hold, direction = SIGNALS[name]
    rows = []
    for pair in sorted({p for members in months.values() for p in members}):
        stem = pair.replace("/", "_").replace(":", "_")
        path = datadir / "futures" / f"{stem}-{timeframe}-futures.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path).reset_index(drop=True)
        if len(df) < 300:
            continue
        fired = (level_signals(df, datadir, pair, 24) if timeframe == "1h" else indicator_signals(df))[signal]
        member = df["date"].dt.strftime("%Y-%m").map(lambda m: pair in months.get(m, ())).to_numpy(bool)
        positions = np.flatnonzero(fired.fillna(False).to_numpy(bool) & member)
        positions = positions[positions < len(df) - hold - 1]
        keep = non_overlapping(positions, hold + 1)
        if not len(keep):
            continue
        entry, exit_ = keep + 1, keep + 1 + hold
        opens, highs, lows = (df[c].to_numpy(float) for c in ("open", "high", "low"))
        worst = np.array([(lows[a:b].min() / opens[a] - 1) if direction > 0 else -(highs[a:b].max() / opens[a] - 1)
                          for a, b in zip(entry, exit_)])
        dates = pd.DatetimeIndex(df["date"])
        rate_path = datadir / "futures" / f"{stem}-1h-funding_rate.feather"
        rates = (pd.read_feather(rate_path).set_index("date")["funding_rate"] if rate_path.exists()
                 else pd.Series(dtype=float))
        paid = funding_between(rates, dates[entry], dates[exit_])
        move = direction * (opens[exit_] / opens[entry] - 1) - direction * paid
        rows.append(pd.DataFrame({"entry": dates[entry], "exit": dates[exit_], "move": move, "worst": worst,
                                  "pair": pair}))
    return pd.concat(rows, ignore_index=True).sort_values("entry").reset_index(drop=True)


def simulate(trades: pd.DataFrame, fraction: float, leverage: float, start: float = 1000.0) -> dict:
    equity, peak, worst_dd = start, start, 0.0
    liquidations, taken, skipped = 0, 0, 0
    open_trades: list[tuple[pd.Timestamp, float, float]] = []
    liquidation_move = 1 / leverage - MAINTENANCE
    events = trades.to_dict("records")
    ruined = None

    def settle(until: pd.Timestamp) -> None:
        nonlocal equity, peak, worst_dd, liquidations, ruined
        open_trades.sort(key=lambda t: t[0])
        while open_trades and open_trades[0][0] <= until:
            exit_time, margin, pnl = open_trades.pop(0)
            equity += pnl
            peak = max(peak, equity)
            worst_dd = min(worst_dd, equity / peak - 1)
            if ruined is None and equity < 0.01 * start:
                ruined = str(exit_time.date())

    for trade in events:
        settle(trade["entry"])
        if ruined:
            break
        used = sum(m for _, m, _ in open_trades)
        margin = fraction * equity
        if margin <= 0 or used + margin > equity + 1e-9:
            skipped += 1
            continue
        notional = margin * leverage
        if trade["worst"] <= -liquidation_move:
            pnl = -margin - notional * FEE
            liquidations += 1
        else:
            pnl = notional * (trade["move"] - 2 * FEE)
        open_trades.append((trade["exit"], margin, pnl))
        taken += 1
    settle(pd.Timestamp.max.tz_localize("UTC"))
    days = max((trades["exit"].max() - trades["entry"].min()).days, 1) if len(trades) else 1
    final = max(equity, 0.0)
    return {"final": round(final, 2), "return": round(final / start - 1, 4),
            "annual": round((final / start) ** (365 / days) - 1, 4) if final > 0 else -1.0,
            "max_drawdown": round(worst_dd, 4), "liquidations": liquidations, "trades": taken,
            "skipped": skipped, "ruined": ruined}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Position size and leverage sweep.")
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)
    months = json.loads(args.universe.read_text(encoding="utf-8"))["months"]
    report: dict = {}
    for name in SIGNALS:
        trades = signal_trades(args.datadir, months, name)
        result: dict = {"grid": {}}
        dev = trades[(trades["exit"] >= windows["development"][0]) & (trades["exit"] < windows["development"][1])]
        net = dev["move"] - 2 * FEE
        result["kelly"] = round(float(net.mean() / net.var()), 3) if len(net) else None
        for f in FRACTIONS:
            for lev in LEVERAGES:
                key = f"f{int(f * 100)}_x{lev}"
                result["grid"][key] = {w: simulate(trades[(trades["exit"] >= a) & (trades["exit"] < b)], f, lev)
                                       for w, (a, b) in windows.items()
                                       if w != "holdout" or name in HOLDOUT_OPEN}
        eligible = [(min(r["development"]["annual"], r["validation"]["annual"]), k)
                    for k, r in result["grid"].items()
                    if r["development"]["max_drawdown"] >= -0.5 and r["validation"]["max_drawdown"] >= -0.5]
        result["choice"] = max(eligible)[1] if eligible else None
        report[name] = result
        print(name, "kelly", result["kelly"], "choice", result["choice"], flush=True)
        for key, r in result["grid"].items():
            print(" ", key, " | ".join(f"{w[:4]} {m['return']:+.0%} dd {m['max_drawdown']:.0%} liq {m['liquidations']}"
                                        f"{' RUIN' if m['ruined'] else ''}" for w, m in r.items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
