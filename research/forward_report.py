"""Daily snapshot of paper books and the forward collector.

Counts only. Forward prices are not averaged, and no hypothesis is scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research.clock_check import read_clock
from research.forward_rules import (
    HORIZONS,
    QUALITY_WINDOW_2_DAYS,
    QUALITY_WINDOW_2_START,
    QUALITY_WINDOW_DAYS,
    QUALITY_WINDOW_START,
    READY_EVENTS,
    quality_window_2_end,
    quality_window_end,
    ready_days,
)
from research.funding_accrual import funding_rate_sum
from research.quality_horizon import quality_files, period_symbol_rows

DUBAI = ZoneInfo("Asia/Dubai")
FEE = 0.00055
CAPITAL = 1000.0
STOP = 0.20


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _trades(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sample_bytes(row: dict, *, include_poly: bool) -> int:
    used = int(row["bytes"])
    if include_poly:
        used += int(row["poly_bytes"])
    return used


def disk_forecast(samples: list[dict]) -> dict | None:
    """Free-space forecast from the measured growth of both labs.

    Polymarket is included only when both ends of the window recorded it.
    A window that gains the field halfway would otherwise treat the existing
    tree as one interval of growth.
    """
    if len(samples) < 2:
        return None
    first, last = samples[0], samples[-1]
    elapsed = last["t"] - first["t"]
    include_poly = "poly_bytes" in first and "poly_bytes" in last
    growth = _sample_bytes(last, include_poly=include_poly) - _sample_bytes(first, include_poly=include_poly)
    if elapsed < 3600 or growth <= 0:
        return None
    per_day = growth / elapsed * 86400
    return {
        "per_day_gb": per_day / 1024 ** 3,
        "days_remaining": last["free"] / per_day,
        "free_gb": last["free"] / 1024 ** 3,
    }


def fresh_quote(quotes: dict | None, symbol: str, now_ms: int | None) -> dict | None:
    row = (quotes or {}).get(symbol) or {}
    received = row.get("received_ms")
    if received is None or now_ms is None:
        return None
    age = int(now_ms) - int(received)
    if age < 0 or age > 3000:
        return None
    bid = row.get("bid")
    ask = row.get("ask")
    if not bid or not ask or float(ask) <= float(bid):
        return None
    return {"bid": float(bid), "ask": float(ask)}


def _entry_ms(trade: dict) -> int | None:
    raw = trade.get("entry_time")
    if not raw:
        return None
    try:
        return int(datetime.fromisoformat(str(raw)).timestamp() * 1000) + 1
    except ValueError:
        return None


def paper_section(root: Path, mids: dict, quotes: dict | None = None, now_ms: int | None = None,
                  funding_sums: dict | None = None) -> dict:
    books = {}
    paper = root / "paper"
    names = sorted(path.parent.name for path in paper.glob("*/state.json")) if paper.exists() else []
    for name in names:
        folder = paper / name
        state = _load(folder / "state.json") or {}
        closed = _trades(folder / "trades.csv")
        fees = sum(float(row["notional"]) * 2 * FEE for row in closed if row.get("notional"))
        funding = sum(float(row["notional"]) * float(row.get("funding") or 0) for row in closed if row.get("notional"))
        realized = sum(float(row["pnl"]) for row in closed if row.get("pnl"))
        open_rows = []
        unrealized = 0.0
        taker = 0.0
        accrued = 0.0
        marked = True
        taker_marked = True
        funding_known = True
        for trade in state.get("open") or []:
            symbol = trade["symbol"]
            side = int(trade.get("direction") or 1)
            notional = float(trade.get("notional") or 0)
            entry = float(trade["entry_price"])
            quote = fresh_quote(quotes, symbol, now_ms)
            mid = (quote["bid"] + quote["ask"]) / 2 if quote else mids.get(symbol)
            if mid is None or entry <= 0:
                marked = False
                open_rows.append({"symbol": symbol, "mark": None})
            else:
                price = side * (float(mid) / entry - 1)
                unrealized += notional * price
                open_rows.append({"symbol": symbol, "entry": trade["entry_price"], "mark": mid,
                                  "price_pnl": notional * price})
            if quote is None or entry <= 0:
                taker_marked = False
            else:
                exit_price = quote["bid"] if side > 0 else quote["ask"]
                taker += notional * side * (exit_price / entry - 1)
            entry_ms = _entry_ms(trade)
            paid = None if funding_sums is None or entry_ms is None else funding_sums.get(f"{symbol}:{entry_ms}")
            if paid is None:
                funding_known = False
            else:
                accrued += -side * float(paid) * notional
        equity = state.get("equity")
        open_notional = sum(float(trade.get("notional") or 0) for trade in state.get("open") or [])
        open_exit_fee = open_notional * 2 * FEE
        exit_fees = open_notional * FEE
        entry_fees = open_notional * FEE
        equity_full = None
        mark_equity = None
        liquidation = None
        if equity is not None and marked:
            equity_full = float(equity) + unrealized - open_exit_fee
        if equity is not None and marked and funding_known:
            mark_equity = float(equity) + unrealized + accrued - entry_fees - exit_fees
        if equity is not None and taker_marked and funding_known:
            liquidation = float(equity) + taker + accrued - entry_fees - exit_fees
        books[name] = {
            "started": state.get("started"),
            "last_hour": state.get("last_hour"),
            "bar_hours": _bar_hours(name),
            "stopped": state.get("stopped"),
            "equity": equity,
            "realized_balance": equity,
            "equity_full": None if equity_full is None else round(equity_full, 4),
            "open_exit_fee": round(open_exit_fee, 4),
            "estimated_exit_fees": round(exit_fees, 4),
            "unbooked_entry_fees": round(entry_fees, 4),
            "accrued_funding": None if not funding_known else round(accrued, 4),
            "mark_to_market_equity": None if mark_equity is None else round(mark_equity, 4),
            "estimated_liquidation_value": None if liquidation is None else round(liquidation, 4),
            "open_funding": "not_included" if not funding_known else "accrued",
            "peak": state.get("peak"),
            "signals": len(closed) + len(state.get("open") or []),
            "closed": len(closed),
            "open": len(state.get("open") or []),
            "realized_pnl": realized,
            "fees_booked": fees,
            "funding_cashflow": funding,
            "unrealized_price_pnl": None if not marked else unrealized,
            "unrealized_pnl": None if not marked else unrealized,
            "open_detail": open_rows,
            "drawdown_vs_capital": None if equity is None or not state.get("peak") else (equity - state["peak"]) / CAPITAL,
            "stop_drawdown": STOP if name in ("vah", "squeeze") else None,
        }
    return books


def _bar_hours(name: str) -> int:
    if name in ("squeeze", "4h_break_3R") or name.startswith("4h"):
        return 4
    return 1


def count_lines(folder: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not folder.exists():
        return counts
    for path in sorted(folder.glob("*.jsonl")):
        counts[path.name] = sum(1 for _ in path.open("rb"))
    return counts


def resources() -> dict:
    usage = shutil.disk_usage("/")
    mem = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                mem[key] = int(rest.strip().split()[0]) / 1024 / 1024
    loadavg = None
    try:
        loadavg = Path("/proc/loadavg").read_text(encoding="utf-8").split()[:3]
    except OSError:
        loadavg = None
    docker = None
    try:
        completed = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.CPUPerc}} {{.MemUsage}}"],
            check=False, capture_output=True, text=True, timeout=20,
        )
        docker = completed.stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        docker = None
    return {
        "disk_free_gb": round(usage.free / 1024 ** 3, 1),
        "disk_used_gb": round(usage.used / 1024 ** 3, 1),
        "mem_available_gb": None if "MemAvailable" not in mem else round(mem["MemAvailable"], 2),
        "loadavg": loadavg,
        "docker": docker,
    }


def quality_windows(root: Path, now: int) -> list[dict]:
    """Which quality files the keeper has written. A written file is not a score."""
    rows = []
    for hours in (24, 48):
        due = QUALITY_WINDOW_START + hours * 3600
        path = root / "forward" / "reports" / f"quality-{hours}h.md"
        rows.append({
            "name": f"{hours}h",
            "due": datetime.fromtimestamp(due, DUBAI).isoformat(),
            "due_reached": now >= due,
            "file_written": path.exists(),
            "scored": False,
        })
    end = quality_window_end()
    rows.append({
        "name": f"{QUALITY_WINDOW_DAYS}d",
        "due": datetime.fromtimestamp(end, DUBAI).isoformat(),
        "due_reached": now >= end,
        "file_written": (root / "forward" / "reports" / "quality-14d.md").exists(),
        "scored": False,
    })
    for hours in (1, 6, 24, 48):
        due = QUALITY_WINDOW_2_START + hours * 3600
        path = root / "forward" / "reports" / f"quality-v2-{hours}h.md"
        rows.append({
            "name": f"24.5-{hours}h",
            "due": datetime.fromtimestamp(due, DUBAI).isoformat(),
            "due_reached": now >= due,
            "file_written": path.exists(),
            "scored": False,
        })
    end_v2 = quality_window_2_end()
    rows.append({
        "name": f"24.5-{QUALITY_WINDOW_2_DAYS}d",
        "due": datetime.fromtimestamp(end_v2, DUBAI).isoformat(),
        "due_reached": now >= end_v2,
        "file_written": False,
        "scored": False,
    })
    return rows


def read_polymarket(moment: datetime | None = None) -> dict | None:
    """Read the poly lab's daily readiness. Absence is not a zero."""
    stamp = (moment or datetime.now(DUBAI)).strftime("%Y-%m-%d")
    path = Path("/home/flugegeheimen/max_poly_lab/data/iter10") / f"readiness-{stamp}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _funding_sums(root: Path) -> dict:
    cache_path = root / "forward" / "funding_cache.json"
    cache = _load(cache_path) or {}
    now_ms = int(time.time() * 1000)
    wanted = []
    paper = root / "paper"
    if paper.exists():
        for path in paper.glob("*/state.json"):
            state = _load(path) or {}
            for trade in state.get("open") or []:
                raw = trade.get("entry_time")
                if not raw or not trade.get("symbol"):
                    continue
                try:
                    entry_ms = int(datetime.fromisoformat(str(raw)).timestamp() * 1000) + 1
                except ValueError:
                    continue
                wanted.append((str(trade["symbol"]), entry_ms))
    sums = {}
    for symbol, entry_ms in wanted:
        key = f"{symbol}:{entry_ms}"
        hit = cache.get(key) or {}
        if hit.get("sum") is not None and now_ms - int(hit.get("t") or 0) < 900_000:
            sums[key] = hit["sum"]
            continue
        total = funding_rate_sum(symbol, entry_ms, now_ms)
        if total is None:
            continue
        cache[key] = {"t": now_ms, "sum": total}
        sums[key] = total
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache) + "\n", encoding="utf-8")
    return sums


def _instrument_quality(root: Path) -> list[dict]:
    folder = root / "forward" / "quality"
    sections = []
    for path in quality_files(folder):
        payload = _load(path) or {}
        sections.append({
            "file": path.name,
            "period": payload.get("period"),
            "symbols": period_symbol_rows(payload),
            "volatility": payload.get("volatility"),
        })
    return sections


def build(root: Path) -> dict:
    status = _load(root / "forward" / "status.json") or {}
    mids = status.get("mids") or {}
    marks = _load(root / "forward" / "marks.json") or {}
    books = paper_section(
        root, mids, quotes=marks.get("symbols") or {}, now_ms=int(time.time() * 1000),
        funding_sums=_funding_sums(root),
    )
    outcomes = status.get("outcomes") or {}
    buckets = status.get("buckets") or {}
    samples = []
    sample_path = root / "forward" / "disk_samples.jsonl"
    if sample_path.exists():
        samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    progress = {
        name: {
            "outcomes": outcomes.get(name, 0),
            "buckets": buckets.get(name, 0),
            "need": READY_EVENTS,
            "ready_days": ready_days(name),
            "horizon_seconds": HORIZONS[name],
            "ready": name in set(status.get("ready") or []),
        }
        for name in HORIZONS
    }
    return {
        "generated_at": datetime.now(DUBAI).isoformat(),
        "profitability_evaluated": False,
        "ready_events": READY_EVENTS,
        "ready_counts_buckets": True,
        "paper": books,
        "hypotheses": progress,
        "quality": {
            "reconnects": status.get("reconnects"),
            "messages": status.get("messages"),
            "duplicate_trade_ids": status.get("duplicate_trade_ids"),
            "trade_gaps_or_reversals": status.get("trade_gaps_or_reversals"),
            "lag_ms": status.get("lag_ms"),
            "latency_ms": status.get("latency_ms"),
            "queue_high_water": status.get("queue_high_water"),
            "book_resets": status.get("book_resets"),
            "book_sequence_gaps": status.get("book_sequence_gaps"),
            "coverage": status.get("coverage"),
            "volatility_fresh": status.get("volatility_fresh"),
            "quality_period": status.get("quality_period"),
            "rss_mb": status.get("rss_mb"),
            "rss_current_mb": status.get("rss_current_mb"),
            "socket_stalls": status.get("socket_stalls"),
            "late_seconds": status.get("late_seconds"),
            "quote_gaps": status.get("quote_gaps"),
            "bbo_same_update": status.get("bbo_same_update"),
            "clock": read_clock(),
            "socket_open_is_not_completeness": True,
        },
        "instruments": _instrument_quality(root),
        "files": {
            "signals": count_lines(root / "forward" / "signals"),
            "outcomes": count_lines(root / "forward" / "outcomes"),
            "trades": count_lines(root / "forward" / "trades"),
        },
        "resources": resources(),
        "disk_forecast": disk_forecast(samples[-48:]),
        "ready": status.get("ready") or [],
        "quality_windows": quality_windows(root, int(time.time())),
        "polymarket": read_polymarket(),
    }


def render(report: dict) -> str:
    lines = [
        f"# Снимок сбора, {report['generated_at']}",
        "",
        "Прибыльность гипотез не считается. Готовность — это срок и число наблюдений, не результат.",
        "",
    ]
    if report["ready"]:
        lines.append("Готовы к заранее записанному тесту, без оценки доходности: " + ", ".join(report["ready"]))
        lines.append("")
    lines.append("## Бумага")
    lines.append("")
    lines.append("Реализованный PnL — сумма закрытых сделок. Нереализованный PnL — открытые позиции. Это не оценка восьми гипотез.")
    for name, book in report["paper"].items():
        schedule = ""
        if book.get("bar_hours") == 4:
            schedule = ", шаг по закрытию 4h свечи (это расписание, не зависание)"
        lines.append(
            f"- {name}: сигналов {book['signals']}, закрыто {book['closed']}, открыто {book['open']}, "
            f"equity {book['equity']}, полная equity {book.get('equity_full')}, "
            f"реализованный баланс {book.get('realized_balance')}, "
            f"нереализованный PnL {book.get('unrealized_pnl')}, "
            f"начисленный funding {book.get('accrued_funding')}, "
            f"оценка комиссии выхода {book.get('estimated_exit_fees')}, "
            f"ещё не списанная комиссия входа {book.get('unbooked_entry_fees')}, "
            f"equity по рынку {book.get('mark_to_market_equity')}, "
            f"оценка закрытия по bid/ask {book.get('estimated_liquidation_value')}, "
            f"реализовано по закрытым {book['realized_pnl']}, "
            f"комиссии закрытых {book['fees_booked']}, "
            f"funding закрытых {book['funding_cashflow']}, "
            f"просадка к 1000 {book['drawdown_vs_capital']}, стоп {book['stop_drawdown']}, "
            f"последний бар {book['last_hour']}{schedule}, остановлен {book['stopped']}"
        )
    lines.extend([
        "",
        "## Гипотезы",
        "",
        "Независимые события — вёдра. Эффективный размер этих гипотез равен числу вёдер. Доходность не считалась.",
        "",
    ])
    for name, item in report["hypotheses"].items():
        lines.append(
            f"- {name}: сырых {item['outcomes']}, независимых вёдер {item['buckets']} из {item['need']}, "
            f"срок {item['ready_days']} суток, горизонт {item['horizon_seconds']} с"
        )
    quality = report["quality"]
    lines.extend([
        "",
        "## Качество",
        "",
        f"- Переподключения: {quality['reconnects']}",
        f"- Сообщения: {quality['messages']}",
        f"- Повторы id сделок: {quality['duplicate_trade_ids']}",
        f"- Разрывы или шаги времени назад: {quality['trade_gaps_or_reversals']}",
        f"- Задержка, мс: {quality['lag_ms']}",
        f"- Слои задержки, мс: {quality.get('latency_ms')}",
        f"- Максимум очереди: {quality.get('queue_high_water')}",
        f"- Период качества: {quality.get('quality_period')}",
        f"- Сбросы стакана: {quality['book_resets']}",
        f"- Разрывы последовательности стакана: {quality.get('book_sequence_gaps')}",
        f"- RSS коллектора, МБ: {quality['rss_mb']}",
        f"- Тишина сокета: {quality.get('socket_stalls')}",
        f"- Опоздавшие секунды: {quality.get('late_seconds')}",
        f"- Пропуски котировки: {quality.get('quote_gaps')}",
        f"- Повторы orderbook.1 с тем же update id: {quality.get('bbo_same_update')}",
        f"- Часы хоста: {quality.get('clock')}",
        "- Открытый сокет не доказывает, что события не терялись.",
        "- Повторный snapshot orderbook.1 с тем же update id подтверждает стакан и не считается повтором сделки.",
        "",
    ])
    for section in report.get("instruments") or []:
        lines.append(f"## Инструменты, период {section.get('period')}, файл {section.get('file')}")
        lines.append("")
        lines.append("Доли этого файла не смешиваются с другим периодом.")
        for row in section.get("symbols") or []:
            lines.append(
                f"- {row['symbol']}: секунд {row['seconds']}, свежих {row['fresh']}, "
                f"ликвидаций {row['liq']} свежих {row['liq_fresh']}, "
                f"скачков от 5 б.п. {row['jump']} свежих {row['jump_fresh']}, "
                f"всплесков объёма {row['spike']} свежих {row['spike_fresh']}"
            )
        lines.append("")
    lines.extend([
        "## Ресурсы",
        "",
        f"- Диск свободен, ГБ: {report['resources']['disk_free_gb']}",
        f"- Память доступна, ГБ: {report['resources']['mem_available_gb']}",
        f"- Прогноз диска: {report.get('disk_forecast')}",
        f"- Loadavg: {report['resources'].get('loadavg')}",
        "",
    ])
    for row in report["resources"].get("docker") or []:
        lines.append(f"- Процесс: {row}")
    if report["resources"].get("docker"):
        lines.append("")
    if report.get("quality_windows"):
        lines.extend(["## Окна качества", ""])
        for row in report["quality_windows"]:
            lines.append(
                f"- {row['name']}: срок {row['due']}, срок наступил {row['due_reached']}, "
                f"файл записан {row['file_written']}, доходность не считалась."
            )
        lines.append("Сторож проверяет срок каждую минуту и пишет файл один раз, когда окно завершено.")
        lines.append("")
    poly = report.get("polymarket") or {}
    if poly:
        lines.extend(["## Polymarket, протоколы", ""])
        for view in poly.get("protocols") or []:
            percent = view.get("valid_pct")
            shown = "нет измерения" if percent is None else f"{100.0 * float(percent):.1f}%"
            lines.append(
                f"- {view.get('protocol_version')}: валидных {shown}, "
                f"независимых событий {view.get('independent_events')}, "
                f"эффективный размер {view.get('effective_sample_size')}, "
                f"готовность {view.get('ready_to_evaluate')}."
            )
            for item in view.get("by_hypothesis") or []:
                lines.append(
                    f"  - {item.get('hypothesis')}: сигналов {item.get('signals')}, "
                    f"валидных {item.get('valid_observations')}, "
                    f"независимых событий {item.get('independent_events')}, "
                    f"эффективный размер {item.get('effective_sample_size')}, "
                    f"готовность {item.get('ready_to_evaluate')}."
                )
        for name, lag in (poly.get("signal_to_result_s") or {}).items():
            lines.append(
                f"- {name}: время от сигнала до результата, с, n={lag.get('n')}, "
                f"min={lag.get('min_s')}, p50={lag.get('p50_s')}, max={lag.get('max_s')}."
            )
        bybit = poly.get("bybit_freshness") or {}
        if bybit:
            lines.append(
                f"- Bybit не старше 5 с: {bybit.get('pct_within_5s')}, "
                f"не старше 15 с: {bybit.get('pct_within_15s')}, образцов {bybit.get('samples')}. "
                "Пороги не снижались."
            )
        reconnects = poly.get("reconnects") or {}
        if reconnects:
            lines.append(
                f"- Закрытия после исправления PING: {reconnects.get('closes')}, "
                f"коды {reconnects.get('close_codes')}, "
                f"с текущего запуска {(poly.get('reconnects_this_process') or {}).get('closes')}."
            )
        seconds = poly.get("bybit_seconds") or {}
        for symbol, item in sorted((seconds.get("symbols") or {}).items()):
            lines.append(
                f"- Bybit секунда {symbol}: возраст {item.get('age_s')}, "
                f"60 с {item.get('usable_for_horizon_60')}, 300 с {item.get('usable_for_horizon_300')}."
            )
        mm = poly.get("mm02") or {}
        if mm:
            lines.append(
                f"- MM02: накоплено {mm.get('queue_observations')}, "
                f"текущий процесс {mm.get('session_queue_observations')}, "
                f"подтверждено {mm.get('depth_confirmed_executions')}."
            )
        for source, item in sorted((poly.get("external") or {}).items()):
            lines.append(f"- {source}: удачных {item.get('ok')}, ошибок {item.get('error')}.")
        arb = poly.get("arbitrage") or {}
        if arb:
            lines.append(
                f"- Арбитраж после издержек, последняя записанная величина: {arb.get('after_all_costs')}. "
                "Доходность не считалась."
            )
        poly_resources = poly.get("resources") or {}
        if poly_resources:
            lines.append(
                f"- Сборщик: RSS {poly_resources.get('rss_mb')} МБ, "
                f"loadavg {poly_resources.get('loadavg')}, "
                f"память доступна {poly_resources.get('mem_available_gb')} ГБ, "
                f"диск свободен {poly_resources.get('disk_free_gb')} ГБ, "
                f"сканер книг {poly_resources.get('scanner_books')}, "
                f"заявок {poly_resources.get('scanner_orders')}."
            )
        lines.append("")
    return "\n".join(lines)


def write(root: Path, daily: bool) -> Path:
    report = build(root)
    folder = root / "forward" / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(DUBAI).strftime("%Y-%m-%d")
    name = f"{stamp}.md" if daily else "latest.md"
    path = folder / name
    text = render(report)
    path.write_text(text, encoding="utf-8")
    (folder / "latest.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if not daily:
        (folder / "latest.md").write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the forward daily report. No scoring.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--daily", action="store_true")
    args = parser.parse_args(argv)
    if not args.loop:
        path = write(args.root, args.daily)
        print(path)
        return 0
    last_daily = None
    while True:
        now = datetime.now(DUBAI)
        stamp = now.strftime("%Y-%m-%d")
        if now.hour == 0 and now.minute >= 5 and last_daily != stamp:
            write(args.root, daily=True)
            last_daily = stamp
        else:
            write(args.root, daily=False)
        time.sleep(900)


if __name__ == "__main__":
    raise SystemExit(main())
