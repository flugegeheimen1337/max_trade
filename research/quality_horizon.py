"""Separate quality files and the 24h and 48h checkpoints.

Periods are listed side by side. Their fresh counts are not added together.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research.coverage_gap import describe_uncovered
from research.forward_rules import (
    QUALITY_FRESH_SHARE,
    QUALITY_WINDOW_2_DAYS,
    QUALITY_WINDOW_2_START,
    QUALITY_WINDOW_DAYS,
    QUALITY_WINDOW_START,
    quality_window_2_end,
    quality_window_end,
)

DUBAI = ZoneInfo("Asia/Dubai")
HORIZONS = (24, 48)
PROSPECTIVE_HOURS = (1, 6, 24, 48)
PROSPECTIVE_PERIOD = "iteration-24.5"


def register_window(root: Path) -> Path:
    path = root / "forward" / "quality_window.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    payload = {
        "name": "iteration-24.2-quality",
        "started": QUALITY_WINDOW_START,
        "days": QUALITY_WINDOW_DAYS,
        "ends": quality_window_end(),
        "hypothesis_clock": 1796046182,
        "horizons_hours": list(HORIZONS),
        "evaluation": "blocked_until_quality_window_sample_and_original_criteria",
        "datasets_merged": False,
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def quality_files(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("hourly-*.json")) if folder.exists() else []
    versioned = [path for path in paths if "iteration-" in path.name]
    return versioned or paths


def period_symbol_rows(payload: dict) -> list[dict]:
    rows = []
    for symbol, hours in sorted((payload.get("hourly") or {}).items()):
        seconds = fresh = liq = liq_fresh = jump = jump_fresh = spike = spike_fresh = 0
        for cell in hours.values():
            seconds += int(cell.get("seconds") or 0)
            fresh += int(cell.get("fresh") or 0)
            liq += int(cell.get("liq") or 0)
            liq_fresh += int(cell.get("liq_fresh") or 0)
            jump += int(cell.get("jump") or 0)
            jump_fresh += int(cell.get("jump_fresh") or 0)
            spike += int(cell.get("spike") or 0)
            spike_fresh += int(cell.get("spike_fresh") or 0)
        rows.append({
            "symbol": symbol,
            "seconds": seconds,
            "fresh": fresh,
            "liq": liq,
            "liq_fresh": liq_fresh,
            "jump": jump,
            "jump_fresh": jump_fresh,
            "spike": spike,
            "spike_fresh": spike_fresh,
        })
    return rows


def render_horizon(root: Path, hours: int, now: int) -> str:
    start = QUALITY_WINDOW_START
    due = start + hours * 3600
    lines = [
        f"# Качество через {hours} ч",
        "",
        f"Старт окна: {datetime.fromtimestamp(start, DUBAI).isoformat()}.",
        f"Отсечка: {datetime.fromtimestamp(due, DUBAI).isoformat()}.",
        f"Сейчас: {datetime.fromtimestamp(now, DUBAI).isoformat()}.",
        "Периоды ниже не складываются в одну долю свежих котировок.",
        "Оценка гипотез этим файлом не открывается.",
        "",
    ]
    uncovered = root / "forward" / "uncovered.json"
    if uncovered.exists():
        try:
            payload = json.loads(uncovered.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            payload = None
        if isinstance(payload, dict):
            lines.extend(describe_uncovered(payload, now))
            lines.append("")
    folder = root / "forward" / "quality"
    files = quality_files(folder)
    if not files:
        lines.append("Файлов качества нет.")
        return "\n".join(lines) + "\n"
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        lines.append(f"## {path.name}")
        lines.append("")
        lines.append(f"Период: {payload.get('period')}.")
        for row in period_symbol_rows(payload):
            lines.append(
                f"- {row['symbol']}: секунд {row['seconds']}, свежих {row['fresh']}, "
                f"ликвидаций {row['liq']} из них свежих {row['liq_fresh']}, "
                f"скачков от 5 б.п. {row['jump']} из них свежих {row['jump_fresh']}, "
                f"всплесков объёма {row['spike']} из них свежих {row['spike_fresh']}"
            )
        lines.append("")
    return "\n".join(lines)


def _period_hours(folder: Path, period: str) -> dict[str, dict]:
    found: dict[str, dict] = {}
    if not folder.exists():
        return found
    for path in sorted(folder.glob(f"hourly-*-{period}.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if payload.get("period") != period:
            continue
        for symbol, hours in (payload.get("hourly") or {}).items():
            dest = found.setdefault(symbol, {})
            for key, cell in hours.items():
                dest[str(key)] = cell
    return found


def prospective_outlook(root: Path, now: int) -> dict:
    """Freshness of the new window only. The failed window is not added in."""
    start = QUALITY_WINDOW_2_START
    end = quality_window_2_end()
    span = end - start
    elapsed = max(0, min(int(now), end) - start)
    hours = _period_hours(root / "forward" / "quality", PROSPECTIVE_PERIOD)
    fresh = recorded = calendar = 0
    for cell_key, cell in (hours.get("BTCUSDT") or {}).items():
        try:
            hour = int(cell_key) * 3600
        except (TypeError, ValueError):
            continue
        if hour + 3600 <= start or hour >= min(int(now), end):
            continue
        piece = min(hour + 3600, min(int(now), end)) - max(hour, start)
        if piece <= 0:
            continue
        calendar += piece
        recorded += int(cell.get("seconds") or 0)
        fresh += int(cell.get("fresh") or 0)
    remaining = max(0, end - int(now))
    ceiling = fresh + remaining
    need = QUALITY_FRESH_SHARE * span
    latencies = []
    latency_path = root / "forward" / "quality" / f"latency-{PROSPECTIVE_PERIOD}.jsonl"
    if latency_path.exists():
        for line in latency_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            stamp = row.get("t")
            if stamp is None or int(stamp) < start or int(stamp) > int(now):
                continue
            latencies.append(row)
    def _pick(name: str):
        values = [row.get(name) for row in latencies if row.get(name) is not None]
        return None if not values else values[-1]
    return {
        "start": start,
        "end": end,
        "days": QUALITY_WINDOW_2_DAYS,
        "elapsed": elapsed,
        "calendar": calendar,
        "btc_recorded": recorded,
        "btc_fresh": fresh,
        "fresh_share": None if calendar == 0 else fresh / calendar,
        "missing_seconds": max(0, calendar - recorded),
        "reachable": ceiling >= need,
        "ceiling_share": None if span == 0 else ceiling / span,
        "gateway_p50": _pick("gateway_p50"),
        "gateway_p95": _pick("gateway_p95"),
        "gateway_p99": _pick("gateway_p99"),
        "samples": len(latencies),
        "old_window_passes": False,
    }


def render_prospective(root: Path, hours: int, now: int) -> str:
    start = QUALITY_WINDOW_2_START
    due = start + hours * 3600
    view = prospective_outlook(root, min(now, due))
    share = view["fresh_share"]
    share_text = "нет данных" if share is None else f"{100 * share:.1f}%"
    ceiling = view["ceiling_share"]
    ceiling_text = "нет данных" if ceiling is None else f"{100 * ceiling:.1f}%"
    lines = [
        f"# Новое окно качества через {hours} ч",
        "",
        f"Старт: {datetime.fromtimestamp(start, DUBAI).isoformat()}.",
        f"Отсечка проверки: {datetime.fromtimestamp(due, DUBAI).isoformat()}.",
        f"Конец окна: {datetime.fromtimestamp(view['end'], DUBAI).isoformat()}.",
        "Это не окно до 24 декабря. Периоды не складываются. Часы гипотез не сдвинуты.",
        "Оценка этим файлом не открывается.",
        "",
        f"- Календарь проверки, с: {view['calendar']}.",
        f"- Записано секунд BTC: {view['btc_recorded']}.",
        f"- Свежих секунд BTC: {view['btc_fresh']}.",
        f"- Доля свежих от календарных секунд: {share_text}.",
        f"- Пропущено секунд: {view['missing_seconds']}. Причина: коллектор не закрыл их в пределах удержания котировки. Записанная секунда без свежести — в ней не было своего orderbook.1.",
        f"- Задержка шлюза, последняя минутная отметка, мс: p50 {view['gateway_p50']}, p95 {view['gateway_p95']}, p99 {view['gateway_p99']}. Отметок: {view['samples']}.",
        f"- Потолок доли, если весь остаток окна будет свежим: {ceiling_text}.",
        f"- Порог 95% ещё достижим: {'да' if view['reachable'] else 'нет'}.",
        "",
    ]
    return "\n".join(lines)


def write_prospective_if_due(root: Path, now: int) -> list[Path]:
    written = []
    folder = root / "forward" / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    for hours in PROSPECTIVE_HOURS:
        path = folder / f"quality-v2-{hours}h.md"
        if path.exists() or now < QUALITY_WINDOW_2_START + hours * 3600:
            continue
        path.write_text(render_prospective(root, hours, now), encoding="utf-8")
        written.append(path)
    return written


def write_if_due(root: Path, now: int) -> list[Path]:
    written = []
    folder = root / "forward" / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    for hours in HORIZONS:
        path = folder / f"quality-{hours}h.md"
        if path.exists() or now < QUALITY_WINDOW_START + hours * 3600:
            continue
        path.write_text(render_horizon(root, hours, now), encoding="utf-8")
        written.append(path)
    return written
