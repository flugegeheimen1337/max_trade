#!/usr/bin/env python3
"""Host operator for futures research. Data downloads and backtests only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.envfile import load_env_file  # noqa: E402
from research.futures_config import render_futures_config, write_json  # noqa: E402
from research.results import load_strategy_result, summarise  # noqa: E402
from research.windows import split_windows  # noqa: E402

RESEARCH_CONFIG = ROOT / "configs" / "futures_research.json"
BASE_CONFIG = ROOT / "configs" / "config.futures-research.json"
RESEARCH_DIR = ROOT / "user_data" / "research"
UNIVERSE_FILE = RESEARCH_DIR / "universe" / "latest.json"
RESULTS_FILE = RESEARCH_DIR / "results.jsonl"
PIT_FILE = RESEARCH_DIR / "universe" / "pit.json"
SPOT_DIR = RESEARCH_DIR / "market" / "spot"
HISTORY_DIR = RESEARCH_DIR / "market" / "bybit_all"
CONTAINER_ROOT = "/freqtrade/user_data"
STRATEGIES = (
    "FtEmaTrend",
    "FtDonchianTrend",
    "FtBollingerReversion",
    "FtSqueezeBreakout",
    "FtMacdTrend",
    "FtMtfMomentum",
    "FtFundingFade",
    "FtOiBreakout",
    "FtCrossMomentum",
)


def load_research() -> dict:
    return json.loads(RESEARCH_CONFIG.read_text(encoding="utf-8"))


def first_wave() -> list[str]:
    if not UNIVERSE_FILE.exists():
        raise SystemExit("Run ./scripts/futures.sh universe first.")
    return json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))["first_wave"]


def listed_candidates() -> list[str]:
    if not UNIVERSE_FILE.exists():
        raise SystemExit("Run ./scripts/futures.sh universe first.")
    payload = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    return [item["symbol"] for item in payload["instruments"] if item["listed"]]


def pair_set(name: str) -> list[str]:
    return first_wave() if name == "first_wave" else listed_candidates()


def container_path(path: Path) -> str:
    return CONTAINER_ROOT + "/" + str(path.relative_to(ROOT / "user_data"))


def compose_run(args: list[str], config_path: Path, *, entrypoint: str | None = None, detach: bool = False) -> int:
    command = ["docker", "compose", "run", "--rm", "--no-deps"]
    command.append("-d" if detach else "-T")
    command.extend([
        "-e", "LAB_MODE=futures_research",
        "-e", f"LAB_CONFIG={container_path(config_path)}",
    ])
    if entrypoint:
        command.extend(["--entrypoint", entrypoint])
    command.append("freqtrade")
    command.extend(args)
    env = os.environ.copy()
    env.update(load_env_file(ROOT / ".env"))
    return subprocess.call(command, cwd=ROOT, env=env)


def render(research: dict, pairs: list[str], timeframe: str, leverage: float, fee: float) -> dict:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    return render_futures_config(
        base,
        exchange=research["exchange"],
        pairs=pairs,
        timeframe=timeframe,
        leverage=leverage,
        notional_per_trade=research["notional_per_trade_usdt"],
        price_stop=research["price_stop"],
        fee=fee,
        max_open_trades=research["max_open_trades"],
        wallet=research["wallet_usdt"],
    )


def cmd_universe() -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "universe.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "15m", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.universe", "--config", "/lab/configs/futures_research.json",
         "--out", container_path(UNIVERSE_FILE)],
        path,
        entrypoint="python3",
    )


def cmd_download(timeframes: list[str], timerange: str | None, pairs: list[str], prepend: bool = False,
                 spot: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "download.json"
    write_json(path, render(research, pairs, "15m", 1.0, research["fees"]["taker"]))
    if spot:
        pairs = [pair.split(":")[0] for pair in pairs if not pair.startswith(("BTC/", "ETH/"))]
    datadir = container_path(SPOT_DIR) if spot else f"{CONTAINER_ROOT}/data/{research['exchange']}"
    return compose_run(
        [
            "download-data",
            "--config", container_path(path),
            "--exchange", research["exchange"],
            "--trading-mode", "spot" if spot else "futures",
            "--pairs", *pairs,
            "--timeframes", *timeframes,
            "--timerange", timerange or f"{research['history_start']}-",
            "--data-format-ohlcv", "feather",
            "--datadir", datadir,
            *(["--prepend"] if prepend else []),
        ],
        path,
    )


def cmd_open_interest(pairs: list[str], start: str | None = None) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "open_interest.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.open_interest", "--pairs", *pairs,
         "--start", start or research["history_start"],
         "--out", container_path(RESEARCH_DIR / "market" / "open_interest")],
        path,
        entrypoint="python3",
    )


def cmd_pit_universe(top: int) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "pit_universe.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    filters = research["filters"]
    return compose_run(
        ["-m", "research.pit_universe", "--datadir", f"{CONTAINER_ROOT}/data/{research['exchange']}",
         "--scan", container_path(UNIVERSE_FILE), "--start", research.get("pit_start", research["history_start"]),
         "--top", str(top), "--min-age-days", str(int(filters["min_listing_age_days"])),
         "--min-turnover", str(filters["min_avg_daily_turnover_usdt"]),
         "--out", container_path(PIT_FILE)],
        path,
        entrypoint="python3",
    )


def cmd_events(timeframes: list[str], window: str) -> int:
    research = load_research()
    if window == "holdout":
        raise SystemExit("The holdout window is reserved for the final test.")
    start, end = windows(research)[window].split("-")
    path = RESEARCH_DIR / "configs" / "events.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.event_study", "--datadir", f"{CONTAINER_ROOT}/data/{research['exchange']}",
         "--pairs", *first_wave(), "--timeframes", *timeframes, "--start", start, "--end", end,
         "--fee", str(research["fees"]["taker"]),
         "--out", container_path(RESEARCH_DIR / "events" / f"{window}.json")],
        path,
        entrypoint="python3",
    )


def data_source(research: dict, wide: bool) -> tuple[str, str, list[str]]:
    """Container datadir, universe file and pairs for the 28 candidates or all Bybit perpetuals."""
    if not wide:
        return (f"{CONTAINER_ROOT}/data/{research['exchange']}", container_path(PIT_FILE), listed_candidates())
    universe = HISTORY_DIR / "pit.json"
    if not universe.exists():
        raise SystemExit("Run ./scripts/futures.sh history instruments|daily|pit|hourly first.")
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    pairs = sorted({pair for members in months.values() for pair in members})
    return container_path(HISTORY_DIR), container_path(universe), pairs


def scan_name(wide: bool, levels: bool) -> str:
    return "signals" + ("-wide" if wide else "") + ("-levels" if levels else "") + ".json"


def cmd_scan(timeframes: list[str], wide: bool = False, levels: bool = False) -> int:
    research = load_research()
    win = windows(research)
    confirmation = f"{win['development'].split('-')[0]}-{win['validation'].split('-')[1]}"
    path = RESEARCH_DIR / "configs" / "scan.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    datadir, universe, pairs = data_source(research, wide)
    args = ["-m", "research.signal_scan", "--datadir", datadir,
            "--oi-dir", container_path(RESEARCH_DIR / "market" / "open_interest"),
            "--pairs", *pairs, "--timeframes", *timeframes,
            "--discovery", win["early"], "--confirmation", confirmation,
            "--fee", str(research["fees"]["taker"]),
            "--out", container_path(RESEARCH_DIR / "scan" / scan_name(wide, levels))]
    if wide:
        args += ["--universe", universe]
    if levels:
        args += ["--levels"]
    return compose_run(args, path, entrypoint="python3")


def cmd_portfolio(holdout: list[str], strategies: list[str], name: str, wide: bool = False, k: int = 3) -> int:
    research = load_research()
    win = windows(research)
    labels = ["holdout"] if holdout else ["early", "development", "validation"]
    folder = RESEARCH_DIR / "portfolio"
    out = folder / (f"{name}-holdout.json" if holdout else f"{name}.json")
    path = RESEARCH_DIR / "configs" / "portfolio.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    datadir, universe, pairs = data_source(research, wide)
    args = ["-m", "research.portfolio", "--datadir", datadir, "--universe", universe, "--pairs", *pairs,
            "--spot-dir", container_path(SPOT_DIR), "--k", str(k),
            "--windows", *[f"{label}={win[label]}" for label in labels],
            "--fee", str(research["fees"]["taker"]), "--stress-fee", str(research["fees"]["stress"]),
            "--out", container_path(out)]
    if strategies:
        args += ["--strategies", *strategies, "--skip-hours"]
    if holdout:
        args += ["--holdout", *holdout, "--previous", container_path(folder / f"{name}.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_grid(holdout: bool) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    labels = ["holdout"] if holdout else ["early", "development", "validation"]
    out = RESEARCH_DIR / "portfolio" / ("grid-holdout.json" if holdout else "grid.json")
    if holdout:
        previous = json.loads(out.with_name("grid.json").read_text(encoding="utf-8"))["results"]["grid"]
        if not all(previous[w]["return"] > 0 and previous[w]["sharpe"] >= 0.5 for w in ("development", "validation")):
            raise SystemExit("grid did not pass development and validation; holdout stays closed")
    path = RESEARCH_DIR / "configs" / "grid.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(["-m", "research.grid", "--datadir", datadir, "--universe", universe,
                        "--windows", *[f"{label}={win[label]}" for label in labels],
                        "--maker", str(research["fees"]["maker"]), "--taker", str(research["fees"]["taker"]),
                        "--out", container_path(out)], path, entrypoint="python3")


def cmd_trades(holdout: str | None, only: str | None = None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, pairs = data_source(research, True)
    labels = ["holdout"] if holdout else ["early", "development", "validation"]
    folder = RESEARCH_DIR / "portfolio"
    out = folder / ("trades-holdout.json" if holdout else "trades-only.json" if only else "trades.json")
    path = RESEARCH_DIR / "configs" / "trades.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.trade_test", "--datadir", datadir, "--universe", universe, "--pairs", *pairs,
            "--scan", container_path(RESEARCH_DIR / "scan" / scan_name(True, True)),
            "--windows", *[f"{label}={win[label]}" for label in labels],
            "--fee", str(research["fees"]["taker"]), "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "trades.json")]
    elif only:
        args += ["--only", only]
    return compose_run(args, path, entrypoint="python3")


def cmd_paper(command: str, strategy: str = "vah", detach: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "paper.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    level_names = ("levels", "1h_break_3R", "1h_retest_3R", "1h_reject_3R", "4h_break_3R")
    if strategy in level_names:
        module, out = "research.paper_levels", RESEARCH_DIR / "paper"
    else:
        module, out = "research.paper_vah", RESEARCH_DIR / "paper" / strategy
    return compose_run(["-m", module, command, "--strategy", strategy, "--out", container_path(out)],
                       path, entrypoint="python3", detach=detach)


def cmd_analog(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    labels = ["holdout"] if holdout else ["early", "development", "validation"]
    folder = RESEARCH_DIR / "portfolio"
    out = folder / ("analog-holdout.json" if holdout else "analog.json")
    path = RESEARCH_DIR / "configs" / "analog.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.analog", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={win[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--configs", holdout, "--previous", container_path(folder / "analog.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_families(family: str, holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    direct = family == "analog_long"
    labels = ["holdout"] if holdout or direct else ["early", "development", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / (f"{family}-holdout.json" if labels == ["holdout"] else f"{family}.json")
    path = RESEARCH_DIR / "configs" / "events.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.events", family, "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={win[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / f"{family}.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_intraday(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"discovery": "20240101-" + win["development"].split("-")[1], "validation": win["validation"],
             "holdout": win["holdout"]}
    labels = ["holdout"] if holdout else ["discovery", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / ("intraday-holdout.json" if holdout else "intraday.json")
    path = RESEARCH_DIR / "configs" / "intraday.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "5m", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.intraday", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={spans[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "intraday.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_sizing() -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    path = RESEARCH_DIR / "configs" / "sizing.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(["-m", "research.sizing", "--datadir", datadir, "--universe", universe, "--windows",
                        *[f"{label}={win[label]}" for label in ("development", "validation", "holdout")],
                        "--out", container_path(RESEARCH_DIR / "events" / "sizing.json")], path, entrypoint="python3")


def cmd_book(detach: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "book.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(["-m", "research.book_recorder", "--out", container_path(RESEARCH_DIR / "book")],
                       path, entrypoint="python3", detach=detach)


def cmd_hysteresis() -> int:
    research = load_research()
    datadir, universe, _ = data_source(research, True)
    out = RESEARCH_DIR / "events" / "hysteresis.json"
    path = RESEARCH_DIR / "configs" / "hysteresis.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.hysteresis", "--datadir", datadir, "--universe", universe,
         "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_flow() -> int:
    research = load_research()
    out = RESEARCH_DIR / "events" / "flow.json"
    path = RESEARCH_DIR / "configs" / "flow.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.flow",
         "--binance", container_path(RESEARCH_DIR / "market" / "binance"),
         "--bybit", container_path(RESEARCH_DIR / "market" / "bybit_all"),
         "--bybit-15m", container_path(ROOT / "user_data" / "data" / "bybit"),
         "--funding", container_path(RESEARCH_DIR / "market" / "bybit_all"),
         "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_fetch_archives(kind: str) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "fetch-archives.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "15m", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.fetch_archives", "--kind", kind, "--workers", "6",
         "--out", container_path(RESEARCH_DIR / "market" / "flow15")],
        path, entrypoint="python3")


def cmd_replicate() -> int:
    research = load_research()
    out = RESEARCH_DIR / "events" / "replicate.json"
    path = RESEARCH_DIR / "configs" / "replicate.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "15m", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.replicate",
         "--binance", container_path(RESEARCH_DIR / "market" / "binance"),
         "--flow", container_path(RESEARCH_DIR / "market" / "flow15"),
         "--funding", container_path(RESEARCH_DIR / "market" / "bybit_all"),
         "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_depth() -> int:
    research = load_research()
    out = RESEARCH_DIR / "events" / "depth.json"
    path = RESEARCH_DIR / "configs" / "depth.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "15m", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.depth_book",
         "--binance", container_path(RESEARCH_DIR / "market" / "binance"),
         "--flow", container_path(RESEARCH_DIR / "market" / "flow15"),
         "--funding", container_path(RESEARCH_DIR / "market" / "bybit_all"),
         "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_edge() -> int:
    research = load_research()
    datadir, universe, _ = data_source(research, True)
    out = RESEARCH_DIR / "events" / "edge.json"
    path = RESEARCH_DIR / "configs" / "edge.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.edge", "--datadir", datadir, "--universe", universe,
         "--oi", container_path(RESEARCH_DIR / "market" / "open_interest"),
         "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_marks(detach: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "forward.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.mark_quotes", "--root", "/freqtrade/user_data/research"],
        path, entrypoint="python3", detach=detach)


def cmd_forward(detach: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "forward.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.forward_recorder", "--out", container_path(RESEARCH_DIR / "forward")],
        path, entrypoint="python3", detach=detach)


def cmd_archive(check: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "forward.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    argv = ["-m", "research.forward_archive", "--root", "/freqtrade/user_data/research"]
    if check:
        argv.append("--check")
    return compose_run(argv, path, entrypoint="python3")


def cmd_keep() -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.call([sys.executable, "-m", "research.lab_keep", "--root", str(ROOT)], env=env, cwd=ROOT)


def cmd_forward_report(loop: bool) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    command = [sys.executable, "-m", "research.forward_report", "--root", str(RESEARCH_DIR)]
    if loop:
        command.append("--loop")
    return subprocess.call(command, env=env)


def cmd_tape(detach: bool = False) -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "tape.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.tape_recorder", "--out", container_path(RESEARCH_DIR / "tape")],
        path, entrypoint="python3", detach=detach)


def cmd_schemes() -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"early": win["early"], "discovery": win["development"], "validation": win["validation"]}
    out = RESEARCH_DIR / "events" / "schemes.json"
    path = RESEARCH_DIR / "configs" / "schemes.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(
        ["-m", "research.schemes", "--datadir", datadir, "--universe", universe,
         "--windows", *[f"{label}={span}" for label, span in spans.items()],
         "--book", container_path(RESEARCH_DIR / "book"), "--out", container_path(out)],
        path, entrypoint="python3")


def cmd_tune(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"early": win["early"], "discovery": win["development"], "validation": win["validation"],
             "holdout": win["holdout"]}
    labels = ["holdout"] if holdout else ["early", "discovery", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / ("tune-holdout.json" if holdout else "tune.json")
    path = RESEARCH_DIR / "configs" / "tune.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.tune", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={spans[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "tune.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_pace(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"early": win["early"], "discovery": win["development"], "validation": win["validation"],
             "holdout": win["holdout"]}
    labels = ["holdout"] if holdout else ["early", "discovery", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / ("pace-holdout.json" if holdout else "pace.json")
    path = RESEARCH_DIR / "configs" / "pace.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.pace", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={spans[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "pace.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_imbalance(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"early": win["early"], "discovery": win["development"], "validation": win["validation"],
             "holdout": win["holdout"]}
    labels = ["holdout"] if holdout else ["early", "discovery", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / ("imbalance-holdout.json" if holdout else "imbalance.json")
    path = RESEARCH_DIR / "configs" / "imbalance.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.imbalance", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={spans[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "imbalance.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_levels(holdout: str | None) -> int:
    research = load_research()
    win = windows(research)
    datadir, universe, _ = data_source(research, True)
    spans = {"early": win["early"], "discovery": win["development"], "validation": win["validation"],
             "holdout": win["holdout"]}
    labels = ["holdout"] if holdout else ["early", "discovery", "validation"]
    folder = RESEARCH_DIR / "events"
    out = folder / ("levels-holdout.json" if holdout else "levels.json")
    path = RESEARCH_DIR / "configs" / "levels.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    args = ["-m", "research.levels", "--datadir", datadir, "--universe", universe,
            "--windows", *[f"{label}={spans[label]}" for label in labels], "--out", container_path(out)]
    if holdout:
        args += ["--holdout", holdout, "--previous", container_path(folder / "levels.json")]
    return compose_run(args, path, entrypoint="python3")


def cmd_history(step: str, shard: str = "0/1") -> int:
    research = load_research()
    path = RESEARCH_DIR / "configs" / "history.json"
    write_json(path, render(research, ["BTC/USDT:USDT"], "1h", 1.0, research["fees"]["taker"]))
    return compose_run(["-m", "research.bybit_history", step, "--out", container_path(HISTORY_DIR), "--shard", shard],
                       path, entrypoint="python3")


def windows(research: dict) -> dict[str, str]:
    start = datetime.strptime(research["history_start"], "%Y%m%d").date()
    end = datetime.now(UTC).date() - timedelta(days=1)
    result = split_windows(start, end, research["split"])
    result["early"] = research["early_window"]
    return result


def completed_runs() -> set[str]:
    if not RESULTS_FILE.exists():
        return set()
    done = set()
    for line in RESULTS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("status") == "DONE":
                done.add(record["run_id"])
    return done


def run_backtest(job: dict, research: dict) -> dict:
    run_id = job["run_id"]
    config_path = RESEARCH_DIR / "configs" / f"{run_id}.json"
    out_dir = RESEARCH_DIR / "backtests" / run_id
    log_dir = RESEARCH_DIR / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    config = render(research, job["pairs"], job["timeframe"], job["leverage"], job["fee"])
    config["lab_oi_dir"] = container_path(RESEARCH_DIR / "market" / "open_interest")
    if job.get("params"):
        config["lab_params"] = job["params"]
    if job.get("universe_file"):
        config["lab_universe_file"] = job["universe_file"]
    write_json(config_path, config)
    started = time.time()
    with (log_dir / f"{run_id}.stdout.log").open("w", encoding="utf-8") as handle:
        command = [
            "docker", "compose", "run", "--rm", "-T", "--no-deps",
            "-e", "LAB_MODE=futures_research",
            "-e", f"LAB_CONFIG={container_path(config_path)}",
            "freqtrade",
            "backtesting",
            "--config", container_path(config_path),
            "--strategy", job["strategy"],
            "--strategy-path", f"{CONTAINER_ROOT}/strategies/futures",
            "--datadir", f"{CONTAINER_ROOT}/data/{research['exchange']}",
            "--timerange", job["timerange"],
            "--cache", "none",
            "--export", "trades",
            "--backtest-directory", container_path(out_dir),
            "--logfile", container_path(log_dir / f"{run_id}.log"),
        ]
        env = os.environ.copy()
        env.update(load_env_file(ROOT / ".env"))
        code = subprocess.call(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    record = {key: value for key, value in job.items() if key != "pairs"}
    record.update({"pairs": len(job["pairs"]), "exit_code": code, "seconds": round(time.time() - started, 1)})
    zips = sorted(out_dir.glob("backtest-result-*.zip"))
    if code != 0 or not zips:
        record["status"] = "FAILED"
        return record
    _name, result = load_strategy_result(zips[-1])
    record["status"] = "DONE"
    record["validation_label"] = "LIMITED_VALIDATION"
    record["limitations"] = [
        "candidate list is today's (delisted coins are missing)" if job.get("universe_file")
        else "universe picked by today's liquidity (survivorship bias)",
        "no spread, slippage, latency or partial fills; stress fee stands in for them",
        "no intrabar detail: stops fill at the stop price",
    ]
    record["summary"] = summarise(result, research["wallet_usdt"])
    return record


def parse_grid(items: list[str]) -> list[dict[str, float]]:
    grid: list[dict[str, float]] = [{}]
    for item in items:
        name, values = item.split("=", 1)
        grid = [dict(base, **{name: float(v)}) for base in grid for v in values.split(",")]
    return grid


def params_label(params: dict[str, float]) -> str:
    return "".join(f"-{key}{value:g}" for key, value in sorted(params.items()))


def cmd_screen(strategies: list[str], timeframes: list[str], leverages: list[float],
               window: str, fee_label: str, workers: int, universe: str,
               grid: list[dict[str, float]] | None = None) -> int:
    research = load_research()
    pairs = pair_set("listed" if universe == "pit" else "first_wave")
    universe_file = container_path(PIT_FILE) if universe == "pit" else None
    if universe == "pit" and not PIT_FILE.exists():
        raise SystemExit("Run ./scripts/futures.sh pit-universe first.")
    timerange = windows(research)[window]
    if window == "holdout":
        raise SystemExit("The holdout window is reserved for the final test.")
    # "zero" is a diagnostic: it shows the gross edge before costs, never a tradable result.
    fee = 0.0 if fee_label == "zero" else research["fees"][fee_label]
    done = completed_runs()
    jobs = []
    for strategy in strategies:
        for timeframe in timeframes:
            for leverage in leverages:
                for params in grid or [{}]:
                    run_id = f"{window}-{strategy}-{timeframe}-x{leverage:g}-{fee_label}{params_label(params)}"
                    if universe == "pit":
                        run_id = f"pit-{run_id}"
                    if run_id in done:
                        continue
                    jobs.append({
                        "run_id": run_id, "window": window, "timerange": timerange,
                        "strategy": strategy, "timeframe": timeframe, "leverage": leverage,
                        "fee_label": fee_label, "fee": fee, "pairs": pairs,
                        "universe": universe, "universe_file": universe_file, "params": params,
                    })
    print(f"{len(jobs)} runs queued, {workers} workers, window {window} {timerange}")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_backtest, job, research): job for job in jobs}
        for future in as_completed(futures):
            record = future.result()
            with RESULTS_FILE.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            summary = record.get("summary") or {}
            if record["status"] != "DONE":
                failures += 1
            print(
                f"{record['status']:<6} {record['run_id']:<55} trades={summary.get('trades')} "
                f"ret={summary.get('total_return')} pf={summary.get('profit_factor')} "
                f"dd={summary.get('max_drawdown_account')}",
                flush=True,
            )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="futures")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("universe")
    sub.add_parser("windows")
    download = sub.add_parser("download")
    download.add_argument("--timeframes", nargs="+", default=["5m", "15m", "1h", "4h"])
    download.add_argument("--timerange")
    download.add_argument("--set", choices=("first_wave", "listed"), default="first_wave")
    download.add_argument("--prepend", action="store_true", help="extend existing data backwards")
    download.add_argument("--spot", action="store_true", help="spot candles into the research spot dir, BTC and ETH excluded")
    oi = sub.add_parser("open-interest")
    oi.add_argument("--set", choices=("first_wave", "listed"), default="first_wave")
    oi.add_argument("--start", help="YYYYMMDD, defaults to history_start")
    scan = sub.add_parser("scan")
    scan.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    scan.add_argument("--wide", action="store_true", help="all Bybit perpetuals from the history step")
    scan.add_argument("--levels", action="store_true", help="add volume-profile and overbought/oversold events")
    history = sub.add_parser("history", help="all Bybit USDT perpetuals, active and closed")
    history.add_argument("step", choices=("instruments", "daily", "pit", "hourly", "listing-funding", "intraday"))
    history.add_argument("--shard", default="0/1", help="i/n for parallel hourly downloads")
    sub.add_parser("edge", help="iteration 20: new mechanisms, holdout stays closed")
    sub.add_parser("hysteresis", help="iteration 21: one 12h rank-hysteresis book, no holdout")
    sub.add_parser("flow", help="iteration 21: Binance flow and the Bybit cross-check, no holdout")
    fetch = sub.add_parser("fetch-archives", help="iteration 22: public trades and one-percent depth, no holdout days")
    fetch.add_argument("--kind", choices=("bybit", "okx", "depth"), required=True)
    sub.add_parser("replicate", help="iteration 22: one 24h flow replication, no holdout")
    sub.add_parser("depth", help="iteration 22: five one-percent depth cells, no holdout")
    tape = sub.add_parser("tape", help="record public trades and liquidations, read-only")
    tape.add_argument("--detach", action="store_true")
    marks = sub.add_parser("marks", help="read-only quotes for open paper symbols, no orders")
    marks.add_argument("--detach", action="store_true")
    forward = sub.add_parser("forward", help="iteration 23: public forward collector, no orders")
    forward.add_argument("--detach", action="store_true")
    archive = sub.add_parser("archive", help="archive finished collector days to zstd parquet")
    archive.add_argument("--check", action="store_true")
    sub.add_parser("keep", help="keep paper and collectors running, no scoring")
    report = sub.add_parser("forward-report", help="iteration 23: daily paper and collection snapshot, no scoring")
    report.add_argument("--loop", action="store_true")
    sub.add_parser("schemes", help="joins of the two surviving signals with fee and funding")
    tune = sub.add_parser("tune", help="percent targets and a 1% stake on the pace signals")
    tune.add_argument("--holdout", help="the configuration chosen in the earlier run")
    pace = sub.add_parser("pace", help="10-50 trades a day, RSI and range breaks, leverage capped at 10")
    pace.add_argument("--holdout", help="the configuration chosen in the earlier run")
    imbalance = sub.add_parser("imbalance", help="stop sweep and three-candle imbalance with 1R risk")
    imbalance.add_argument("--holdout", help="the configuration chosen in the earlier run")
    levels = sub.add_parser("levels", help="support/resistance levels with 1R risk")
    levels.add_argument("--holdout", help="the configuration chosen in the earlier run")
    book = sub.add_parser("book", help="record the public order book once a minute, read-only")
    book.add_argument("--detach", action="store_true")
    sub.add_parser("sizing", help="position size and leverage for the selected signals")
    intraday = sub.add_parser("intraday", help="level breakouts on 5m and 15m")
    intraday.add_argument("--holdout", help="the configuration chosen in the earlier run")
    families = sub.add_parser("families", help="iteration 12 event families as trades")
    families.add_argument("family", choices=("listings", "btc_lag", "time", "cascade", "ml", "analog_long"))
    families.add_argument("--holdout", help="the configuration chosen in the earlier run")
    analog = sub.add_parser("analog", help="nearest-neighbour analog forecasts on 1h")
    analog.add_argument("--holdout", help="the WxH config chosen in the earlier run")
    paper = sub.add_parser("paper", help="paper observation of research candidates, no orders")
    paper.add_argument("paper_command", choices=("run", "once", "status"))
    paper.add_argument("--detach", action="store_true")
    paper.add_argument("--strategy", choices=("vah", "squeeze", "levels", "1h_break_3R", "1h_retest_3R",
                                              "1h_reject_3R", "4h_break_3R"), default="vah")
    grid = sub.add_parser("grid", help="monthly grid bot on the wide universe")
    grid.add_argument("--holdout", action="store_true")
    trades = sub.add_parser("trades", help="confirmed level-scan signals traded with fixed slots")
    trades.add_argument("--holdout", help="signal|timeframe|horizon chosen in the earlier run")
    trades.add_argument("--only", help="rerun one signal|timeframe|horizon outside the holdout")
    portfolio = sub.add_parser("portfolio")
    portfolio.add_argument("--holdout", nargs="*", default=[], help="strategies that passed, run once on holdout")
    portfolio.add_argument("--strategies", nargs="*", default=[])
    portfolio.add_argument("--name", default="results", help="results file name in user_data/research/portfolio")
    portfolio.add_argument("--wide", action="store_true", help="all Bybit perpetuals from the history step")
    portfolio.add_argument("--k", type=int, default=3, help="coins per leg in ranked strategies")
    pit = sub.add_parser("pit-universe")
    pit.add_argument("--top", type=int, default=12)
    events = sub.add_parser("events")
    events.add_argument("--timeframes", nargs="+", default=["15m", "1h"])
    events.add_argument("--window", choices=("development", "validation", "holdout"), default="development")
    screen = sub.add_parser("screen")
    screen.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    screen.add_argument("--timeframes", nargs="+", default=["15m", "1h"])
    screen.add_argument("--leverages", nargs="+", type=float, default=[1.0])
    screen.add_argument("--window", choices=("early", "development", "validation", "holdout"), default="development")
    screen.add_argument("--fee", choices=("taker", "stress", "zero"), default="taker")
    screen.add_argument("--workers", type=int, default=4)
    screen.add_argument("--universe", choices=("first_wave", "pit"), default="first_wave")
    screen.add_argument("--grid", nargs="*", default=[], help="name=v1,v2 strategy parameters")
    args = parser.parse_args(argv)
    if args.command == "universe":
        return cmd_universe()
    if args.command == "windows":
        print(json.dumps(windows(load_research()), indent=2))
        return 0
    if args.command == "download":
        return cmd_download(args.timeframes, args.timerange, pair_set(args.set), args.prepend, args.spot)
    if args.command == "open-interest":
        return cmd_open_interest(pair_set(args.set), args.start)
    if args.command == "scan":
        return cmd_scan(args.timeframes, args.wide, args.levels)
    if args.command == "edge":
        return cmd_edge()
    if args.command == "hysteresis":
        return cmd_hysteresis()
    if args.command == "flow":
        return cmd_flow()
    if args.command == "fetch-archives":
        return cmd_fetch_archives(args.kind)
    if args.command == "replicate":
        return cmd_replicate()
    if args.command == "depth":
        return cmd_depth()
    if args.command == "tape":
        return cmd_tape(args.detach)
    if args.command == "marks":
        return cmd_marks(args.detach)
    if args.command == "forward":
        return cmd_forward(args.detach)
    if args.command == "archive":
        return cmd_archive(check=args.check)
    if args.command == "keep":
        return cmd_keep()
    if args.command == "forward-report":
        return cmd_forward_report(args.loop)
    if args.command == "schemes":
        return cmd_schemes()
    if args.command == "tune":
        return cmd_tune(args.holdout)
    if args.command == "pace":
        return cmd_pace(args.holdout)
    if args.command == "imbalance":
        return cmd_imbalance(args.holdout)
    if args.command == "levels":
        return cmd_levels(args.holdout)
    if args.command == "book":
        return cmd_book(args.detach)
    if args.command == "sizing":
        return cmd_sizing()
    if args.command == "intraday":
        return cmd_intraday(args.holdout)
    if args.command == "families":
        return cmd_families(args.family, args.holdout)
    if args.command == "analog":
        return cmd_analog(args.holdout)
    if args.command == "paper":
        return cmd_paper(args.paper_command, args.strategy, args.detach)
    if args.command == "grid":
        return cmd_grid(args.holdout)
    if args.command == "trades":
        return cmd_trades(args.holdout, args.only)
    if args.command == "history":
        return cmd_history(args.step, args.shard)
    if args.command == "portfolio":
        return cmd_portfolio(args.holdout, args.strategies, args.name, args.wide, args.k)
    if args.command == "pit-universe":
        return cmd_pit_universe(args.top)
    if args.command == "events":
        return cmd_events(args.timeframes, args.window)
    if args.command == "screen":
        return cmd_screen(args.strategies, args.timeframes, args.leverages,
                          args.window, args.fee, args.workers, args.universe,
                          parse_grid(args.grid))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
