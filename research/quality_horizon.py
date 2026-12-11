"""Separate quality files and the 24h and 48h checkpoints.

Periods are listed side by side. Their fresh counts are not added together.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research.coverage_gap import describe_uncovered
from research.forward_rules import QUALITY_WINDOW_DAYS, QUALITY_WINDOW_START, quality_window_end

DUBAI = ZoneInfo("Asia/Dubai")
HORIZONS = (24, 48)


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
