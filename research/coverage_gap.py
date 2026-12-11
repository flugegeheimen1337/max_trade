"""Uncovered intervals are recorded and kept out of the fresh counts.

Machine-off time and a dead collector are not quality observations. A later
quote does not fill the hole.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research.forward_rules import QUALITY_WINDOW_DAYS, QUALITY_WINDOW_START, quality_window_end

DUBAI = ZoneInfo("Asia/Dubai")

TORN_REASON = (
    "Хвост файла сделок оборван после выключения машины. "
    "Чтение json.loads приняло нули в начале хвоста за utf-32-be и выбросило UnicodeDecodeError. "
    "Пропущенные секунды не свежие и не заполняются поздней котировкой."
)
GAP_REASON = (
    "Сбор остановился. Пропущенные секунды не свежие и не заполняются поздней котировкой."
)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, DUBAI).isoformat(timespec="milliseconds")


def _load(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def note_collection_gap(path: Path, last_ms: int, reason: str) -> dict:
    """Open one uncovered interval at the last complete record. Do not fill it."""
    payload = _load(path)
    if payload.get("last_record_received_ms") == last_ms:
        return payload
    payload["last_record_received_ms"] = last_ms
    payload["last_record_iso"] = _iso(last_ms)
    payload["resume_received_ms"] = None
    payload["resume_iso"] = None
    payload["duration_s"] = None
    payload["covered"] = False
    payload["counts_as_fresh"] = False
    payload["filled"] = False
    payload["reason"] = reason
    _write(path, payload)
    return payload


def note_resume(path: Path, resume_ms: int) -> dict | None:
    """Close the open interval at the first new receipt. The seconds stay uncovered."""
    payload = _load(path)
    start = payload.get("last_record_received_ms")
    if start is None or payload.get("resume_received_ms"):
        return payload or None
    payload["resume_received_ms"] = resume_ms
    payload["resume_iso"] = _iso(resume_ms)
    payload["duration_s"] = (resume_ms - int(start)) / 1000
    payload["covered"] = False
    payload["counts_as_fresh"] = False
    payload["filled"] = False
    parts = payload.get("parts") or {}
    collector = parts.get("collector_down")
    if isinstance(collector, dict) and collector.get("end_iso") is None:
        collector["end_iso"] = payload["resume_iso"]
        collector["end_ms"] = resume_ms
        collector["counts_as_fresh"] = False
        if collector.get("start_ms") is not None:
            collector["duration_s"] = (resume_ms - int(collector["start_ms"])) / 1000
    _write(path, payload)
    return payload


def annotate_host_off(path: Path, start_iso: str, end_iso: str, start_ms: int, end_ms: int) -> dict:
    """Name the machine-off part. It is not added to the fresh seconds."""
    payload = _load(path)
    parts = payload.get("parts") or {}
    parts["host_off"] = {
        "start_iso": start_iso,
        "end_iso": end_iso,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_s": (end_ms - start_ms) / 1000,
        "counts_as_fresh": False,
    }
    parts["collector_down"] = parts.get("collector_down") or {
        "start_iso": end_iso,
        "start_ms": end_ms,
        "end_iso": payload.get("resume_iso"),
        "end_ms": payload.get("resume_received_ms"),
        "counts_as_fresh": False,
    }
    if payload.get("resume_received_ms") and parts["collector_down"].get("end_ms") is None:
        parts["collector_down"]["end_iso"] = payload.get("resume_iso")
        parts["collector_down"]["end_ms"] = payload.get("resume_received_ms")
    down_start = parts["collector_down"].get("start_ms")
    down_end = parts["collector_down"].get("end_ms")
    if down_start is not None and down_end is not None:
        parts["collector_down"]["duration_s"] = (int(down_end) - int(down_start)) / 1000
    payload["parts"] = parts
    payload["covered"] = False
    payload["counts_as_fresh"] = False
    _write(path, payload)
    return payload


def overlap_seconds(start: float, end: float, window_start: float, window_end: float) -> float:
    lo = max(start, window_start)
    hi = min(end, window_end)
    if hi <= lo:
        return 0.0
    return hi - lo


def describe_uncovered(payload: dict, now: int) -> list[str]:
    start_ms = payload.get("last_record_received_ms")
    if start_ms is None:
        return []
    start = int(start_ms) / 1000
    end_ms = payload.get("resume_received_ms")
    lines = [
        "Непокрытый интервал не входит в свежие секунды и не заполняется поздней котировкой.",
    ]
    if end_ms is None:
        end = float(now)
        lines.append(
            f"Открыт с {payload.get('last_record_iso')}. Конец ещё не наблюдался. "
            f"К текущему моменту прошло {end - start:.3f} с."
        )
    else:
        end = int(end_ms) / 1000
        lines.append(
            f"С {payload.get('last_record_iso')} по {payload.get('resume_iso')} "
            f"({payload.get('duration_s')} с)."
        )
    for hours in (24, 48):
        window_end = QUALITY_WINDOW_START + hours * 3600
        span = overlap_seconds(start, end, QUALITY_WINDOW_START, window_end)
        lines.append(f"Пересечение с окном {hours} ч: {span:.3f} с. В свежие не входит.")
    span = overlap_seconds(start, end, QUALITY_WINDOW_START, quality_window_end())
    lines.append(
        f"Пересечение с окном {QUALITY_WINDOW_DAYS} суток: {span:.3f} с. В свежие не входит."
    )
    parts = payload.get("parts") or {}
    host = parts.get("host_off") or {}
    if host.get("duration_s") is not None:
        lines.append(
            f"Выключение машины: {host.get('start_iso')} — {host.get('end_iso')} "
            f"({host.get('duration_s')} с). Это не наблюдение качества."
        )
    collector = parts.get("collector_down") or {}
    if collector.get("start_iso"):
        lines.append(
            f"Неисправность коллектора: {collector.get('start_iso')} — {collector.get('end_iso')}. "
            "Это не наблюдение качества."
        )
    return lines
