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


def _window_counts(cells: dict, start: int, now: int, end: int) -> tuple[int, int, int]:
    fresh = recorded = calendar = 0
    limit = min(int(now), end)
    for cell_key, cell in cells.items():
        try:
            hour = int(cell_key) * 3600
        except (TypeError, ValueError):
            continue
        if hour + 3600 <= start or hour >= limit:
            continue
        piece = min(hour + 3600, limit) - max(hour, start)
        if piece <= 0:
            continue
        calendar += piece
        recorded += int(cell.get("seconds") or 0)
        fresh += int(cell.get("fresh") or 0)
    return calendar, recorded, fresh


def _window_marks(cells: dict, start: int, now: int, end: int) -> dict:
    """Seconds that contained a print. A quiet second is not a stream gap.

    These counts are not added to the BTC freshness budget. The same outage
    is already in the missing or unfresh seconds.
    """
    depth = trade = liq = 0
    limit = min(int(now), end)
    for cell_key, cell in cells.items():
        try:
            hour = int(cell_key) * 3600
        except (TypeError, ValueError):
            continue
        if hour + 3600 <= start or hour >= limit:
            continue
        depth += int(cell.get("depth") or 0)
        trade += int(cell.get("trade") or 0)
        liq += int(cell.get("liq") or 0)
    return {"depth": depth, "trade": trade, "liq": liq}


def _window_gap(root: Path, start: int, now: int) -> dict | None:
    path = root / "forward" / "uncovered.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    last = payload.get("last_record_received_ms")
    if last is None:
        return None
    last_s = int(last) / 1000
    if last_s < start or last_s > int(now):
        return None
    return {
        "duration_s": payload.get("duration_s"),
        "resume_iso": payload.get("resume_iso"),
        "counts_as_fresh": False,
        "filled": False,
    }


def prospective_outlook(root: Path, now: int) -> dict:
    """Freshness of the new window only. The failed window is not added in."""
    start = QUALITY_WINDOW_2_START
    end = quality_window_2_end()
    span = end - start
    elapsed = max(0, min(int(now), end) - start)
    hours = _period_hours(root / "forward" / "quality", PROSPECTIVE_PERIOD)
    calendar, recorded, fresh = _window_counts(hours.get("BTCUSDT") or {}, start, now, end)
    symbols = []
    for symbol, cells in sorted(hours.items()):
        _own_calendar, symbol_recorded, symbol_fresh = _window_counts(cells, start, now, end)
        share = None if calendar == 0 else symbol_fresh / calendar
        symbols.append({
            "symbol": symbol,
            "recorded": symbol_recorded,
            "fresh": symbol_fresh,
            "share": share,
        })
    below = [
        row for row in symbols
        if row["share"] is not None and row["share"] < QUALITY_FRESH_SHARE
    ]
    remaining = max(0, end - int(now))
    ceiling = fresh + remaining
    need = QUALITY_FRESH_SHARE * span
    unfresh = max(0, calendar - fresh)
    allowed_unfresh = (1 - QUALITY_FRESH_SHARE) * span
    stale_seconds = max(0, recorded - fresh)
    still_need = max(0.0, need - fresh)
    required_remainder = None if remaining <= 0 else still_need / remaining
    marks = _window_marks(hours.get("BTCUSDT") or {}, start, now, end)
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
        "stale_seconds": stale_seconds,
        "unfresh_seconds": unfresh,
        "allowed_unfresh": allowed_unfresh,
        "unfresh_budget": allowed_unfresh - unfresh,
        "required_remainder": required_remainder,
        "stream_marks": marks,
        "reachable": ceiling >= need,
        "ceiling_share": None if span == 0 else ceiling / span,
        "gateway_p50": _pick("gateway_p50"),
        "gateway_p95": _pick("gateway_p95"),
        "gateway_p99": _pick("gateway_p99"),
        "samples": len(latencies),
        "symbols": symbols,
        "symbols_below_95": [row["symbol"] for row in below],
        "gap": _window_gap(root, start, now),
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
        f"- Доля свежих BTC от календарных секунд: {share_text}.",
        f"- Пропущено секунд BTC: {view['missing_seconds']}. Причина: коллектор не закрыл их в пределах удержания котировки. Записанная секунда без свежести — в ней не было своего orderbook.1.",
        f"- Несвежих секунд BTC: {view['unfresh_seconds']}, из них нет строки {view['missing_seconds']}, записано без свежести {view['stale_seconds']}. Бюджет несвежих до порога 95% на всё окно: израсходовано {view['unfresh_seconds']:.0f} с, осталось {view['unfresh_budget']:.0f} с из {view['allowed_unfresh']:.0f}.",
        f"- Разрывы потоков в этот бюджет не входят и с пропуском строки повторно не складываются.",
        f"- Задержка получения относительно биржевого времени, последняя минутная отметка, мс: p50 {view['gateway_p50']}, p95 {view['gateway_p95']}, p99 {view['gateway_p99']}. Отметок: {view['samples']}.",
        f"- Потолок доли BTC, если весь остаток окна будет свежим: {ceiling_text}.",
        f"- Свежесть, которая ещё нужна на оставшемся периоде: {_remainder_text(view.get('required_remainder'))}.",
        f"- Порог 95% для BTC ещё достижим: {'да' if view['reachable'] else 'нет'}. Ориентир не переносится на остальные имена.",
        "",
        "Свежесть каждого инструмента считается тем же календарём, что и BTC. Доля ниже 95% здесь — диагностика, не новый порог.",
        "",
    ]
    for row in view.get("symbols") or []:
        row_share = row.get("share")
        row_text = "нет данных" if row_share is None else f"{100 * row_share:.1f}%"
        lines.append(
            f"- {row['symbol']}: записано {row['recorded']}, свежих {row['fresh']}, доля {row_text}."
        )
    gap = view.get("gap") or {}
    if gap:
        lines.extend([
            "",
            f"- Разрыв внутри окна, с: {gap.get('duration_s')}. Возобновление: {gap.get('resume_iso')}.",
            "- Этот разрыв не свежий и не заполнен поздней котировкой.",
        ])
    lines.extend([
        "",
        "Свежесть стакана до и после 15 декабря 2026, 13:42:27 Asia/Dubai, считается одинаково: своя секунда получения и возраст не больше 3 секунд.",
        "Глубина, сделки, ликвидации и тикер до этого момента при позднем закрытии могли прийти уже из следующей секунды. Времени sealed_ms у тех строк нет, поэтому доступность алгоритму для них не измерена.",
        "После 13:42:27 строка доступна алгоритму в sealed_ms и не содержит сообщения, полученного после конца своей секунды. Эти поля со строками до разреза не складываются. Старт окна и порог не сдвинуты.",
        "",
    ])
    return "\n".join(lines)


def _remainder_text(share) -> str:
    if share is None:
        return "нет данных"
    return f"{100 * float(share):.1f}%"


def last_btc_row(path: Path) -> dict | None:
    """Newest sealed BTC second. Read-only. A missing file stays missing."""
    if not path.exists():
        return None
    try:
        blob = path.read_bytes()[-400_000:]
    except OSError:
        return None
    start = blob.rfind(b"\x1f\x8b")
    if start < 0:
        return None
    import gzip
    try:
        text = gzip.decompress(blob[start:]).decode("utf-8")
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError):
        return None
    chosen = None
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("s") == "BTCUSDT":
            chosen = row
    return chosen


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
