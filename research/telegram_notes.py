"""Compact Telegram notes for both labs.

Monitoring only. Strategies, thresholds, and collectors are not changed here.
Missing figures stay missing. Unfinished research is not scored.
"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from research.forward_rules import HORIZONS, READY_EVENTS, ready_days

DUBAI = ZoneInfo("Asia/Dubai")
LIMIT = 3800
SILENCE_SECONDS = 15 * 60
REPEAT_WINDOW = 3600
REPEAT_COUNT = 3
REPEAT_COOLDOWN = 6 * 3600
STALL_SECONDS = 30 * 60
CEILING_ROWS = 50
CAPITAL = 1000.0
POLY_ROOT = Path("/home/flugegeheimen/max_poly_lab")
MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
MAIN = {"vah": "VAH Long", "squeeze": "Compression Short"}
CONTROLS = {
    "1h_break_3R": "1h Break",
    "1h_reject_3R": "1h Reject",
    "1h_retest_3R": "1h Retest",
    "4h_break_3R": "4h Break",
}
HYPOTHESIS_NAMES = {
    "liquidation_cascade": "Каскад ликвидаций",
    "liquidation_exhaustion": "Истощение ликвидаций",
    "book_imbalance": "Дисбаланс стакана",
    "microprice_deviation": "Отклонение микроцены",
    "spread_recovery": "Возврат спреда",
    "liquidity_recovery": "Возврат ликвидности",
    "large_trade_impact": "Крупная сделка",
    "oi_liquidation": "OI и ликвидации",
}
COLLECTORS = {
    "paper-vah": "VAH Long",
    "paper-squeeze": "Compression Short",
    "paper-levels": "Бумага уровней",
    "tape": "Лента",
    "book": "Минутный стакан",
    "forward": "Коллектор Bybit",
    "marks": "Котировки бумаги",
    "poly-iter10": "Polymarket снимок",
    "poly-iter5": "Сканер стаканов",
}
COMMANDS = ("status", "pnl", "trade", "poly", "research", "health", "report", "errors")


def esc(value) -> str:
    return html.escape(str(value), quote=False)


def money(value) -> str:
    if value is None:
        return "нет данных"
    return f"{float(value):+.2f}"


def plain_money(value) -> str:
    if value is None:
        return "нет данных"
    return f"{float(value):.2f}"


def percent(value) -> str:
    """`value` is a fraction. Missing stays missing."""
    if value is None:
        return "нет данных"
    return f"{float(value) * 100:+.2f}%"


def share(value) -> str:
    if value is None:
        return "нет данных"
    return f"{float(value) * 100:.2f}%"


def age_text(seconds) -> str:
    if seconds is None:
        return "нет данных"
    seconds = float(seconds)
    if seconds < 0:
        return "нет данных"
    if seconds < 10:
        return f"{seconds:.1f} с"
    if seconds < 90:
        return f"{seconds:.0f} с"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} мин"
    return f"{seconds / 3600:.1f} ч"


def flag(value) -> str:
    if value is None:
        return "нет данных"
    return "да" if value else "нет"


def stamp(moment: datetime) -> str:
    local = moment.astimezone(DUBAI)
    return f"{local.day} {MONTHS[local.month - 1]} {local.year}, {local.hour:02d}:{local.minute:02d} Asia/Dubai"


def when(raw) -> str:
    if not raw:
        return "нет данных"
    try:
        moment = datetime.fromisoformat(str(raw))
    except ValueError:
        return esc(raw)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=DUBAI)
    return stamp(moment)


def dot(age_s, up) -> str:
    if up is False or (age_s is not None and age_s > SILENCE_SECONDS):
        return "🔴"
    if up is None and age_s is None:
        return "⚪"
    if age_s is not None and age_s > 90:
        return "🟡"
    if up is True or (age_s is not None and age_s <= 90):
        return "🟢"
    return "🟡"


def parse_command(text: str | None) -> str | None:
    if not text:
        return None
    token = text.strip().split()[0]
    name, _, _ = token.partition("@")
    if not name.startswith("/"):
        return None
    return name[1:].lower()


def chat_allowed(chat_id, allowed) -> bool:
    return str(chat_id) in {str(item) for item in allowed}


def reply_for(chat_id, allowed, text, facts) -> list[str] | None:
    """None means do not answer. Unauthorized chats get nothing."""
    if not chat_allowed(chat_id, allowed):
        return None
    command = parse_command(text)
    if command is None:
        return None
    return command_messages(command, facts)


def poly_limits() -> tuple[int, int] | None:
    """Read the registered poly thresholds. Display only."""
    try:
        import sys
        root = str(POLY_ROOT)
        for extra in (f"{root}/src", f"{root}/.pydeps"):
            if extra not in sys.path:
                sys.path.append(extra)
        from poly_lab.tape_rules import MIN_DAYS, MIN_VALID
        return int(MIN_VALID), int(MIN_DAYS)
    except Exception:
        return None


def _load(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _rows(path: Path):
    if not path.exists():
        return
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        return
    with handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _tail_rows(path: Path, max_bytes: int = 262144):
    """Recent lines only. A growing journal is not read from the first byte."""
    if not path.exists():
        return
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - max_bytes))
            blob = handle.read().decode("utf-8", "replace")
    except OSError:
        return
    lines = blob.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]
    for line in lines:
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def growth_bytes(samples: list[dict], now: float, key: str, span: int = 86400):
    usable = [row for row in samples if row.get(key) is not None and row.get("t") is not None]
    if len(usable) < 2:
        return None
    latest = max(usable, key=lambda row: row["t"])
    prior = [row for row in usable if row["t"] <= latest["t"] - span * 0.8 and row["t"] <= now]
    if not prior:
        return None
    old = max(prior, key=lambda row: row["t"])
    if latest["t"] - old["t"] < span * 0.8:
        return None
    return int(latest[key]) - int(old[key])


def size_text(amount) -> str:
    if amount is None:
        return "нет снимка суточной давности"
    value = float(amount)
    sign = "+" if value >= 0 else "−"
    magnitude = abs(value)
    if magnitude >= 1024 ** 3:
        return f"{sign}{magnitude / 1024 ** 3:.2f} ГБ"
    if magnitude >= 1024 ** 2:
        return f"{sign}{magnitude / 1024 ** 2:.1f} МБ"
    return f"{sign}{magnitude / 1024:.1f} КБ"


def _exit_unix(row: dict) -> float | None:
    raw = row.get("exit_time") or row.get("exit_due")
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=DUBAI)
    return moment.timestamp()


def closed_pnl_since(rows: list[dict], since: float) -> tuple[float | None, int]:
    total = 0.0
    count = 0
    seen = False
    for row in rows:
        moment = _exit_unix(row)
        if moment is None or moment < since:
            continue
        if row.get("pnl") in (None, ""):
            continue
        seen = True
        total += float(row["pnl"])
        count += 1
    if not seen:
        return None, 0
    return total, count


def trade_key(row: dict) -> str:
    return "|".join((
        str(row.get("symbol") or ""),
        str(row.get("entry_time") or ""),
        str(row.get("exit_time") or row.get("exit_due") or ""),
        str(row.get("pnl") or ""),
    ))


def direction_label(value) -> str:
    try:
        side = float(value)
    except (TypeError, ValueError):
        return "направление не указано"
    if side > 0:
        return "лонг"
    if side < 0:
        return "шорт"
    return "направление не указано"


def account_block(name: str, book: dict | None, day_pnl, day_count, prior_close) -> str:
    title = MAIN.get(name) or CONTROLS.get(name) or name
    if not book:
        return f"<b>{esc(title)}</b>\nсчёт недоступен"
    close = book.get("estimated_liquidation_value")
    realized = book.get("realized_pnl")
    unrealized = book.get("unrealized_pnl")
    ret = None if close is None else float(close) / CAPITAL - 1
    change = None if prior_close is None or close is None else float(close) - float(prior_close)
    lines = [
        f"<b>{esc(title)}</b>",
        f"реализовано {money(realized)} · нереализовано {money(unrealized)}",
        f"оценка закрытия {plain_money(close)} · доходность {percent(ret)}",
    ]
    if day_pnl is None and day_count == 0:
        day = "закрытий за 24 ч нет"
    elif day_pnl is None:
        day = "закрытия за 24 ч: нет данных"
    else:
        day = f"закрытия за 24 ч {money(day_pnl)} ({day_count})"
    snap = "нет снимка суточной давности" if change is None else money(change)
    lines.append(f"за сутки: {day}; оценка закрытия к снимку: {snap}")
    lines.append(f"открыто {book.get('open') if book.get('open') is not None else 'нет данных'} · "
                 f"закрыто {book.get('closed') if book.get('closed') is not None else 'нет данных'}")
    if book.get("stopped"):
        lines.append(f"стоп: {esc(book['stopped'])}")
    if book.get("stale"):
        lines.append("снимок счёта устарел")
    return "\n".join(lines)


def control_line(name: str, book: dict | None) -> str:
    title = CONTROLS[name]
    if not book:
        return f"{esc(title)}: счёт недоступен"
    stopped = f" · стоп {esc(book['stopped'])}" if book.get("stopped") else ""
    return (
        f"{esc(title)}: реал. {money(book.get('realized_pnl'))} · "
        f"нереализ. {money(book.get('unrealized_pnl'))} · "
        f"закр. {book.get('closed') if book.get('closed') is not None else 'нет данных'} · "
        f"откр. {book.get('open') if book.get('open') is not None else 'нет данных'}{stopped}"
    )


def explore_lines(facts: dict) -> list[str]:
    """Exploratory books already measured. A pass is not confirmed profit."""
    payload = facts.get("explore") or {}
    studies = payload.get("studies") or []
    if not studies:
        return [
            "<b>Поиск преимущества</b>",
            "Новых exploratory-книг в снимке нет.",
            "Подтверждённой прибыльности после издержек по-прежнему нет.",
        ]
    closed = " Этап свечей закрыт." if payload.get("stage_closed") else ""
    lines = [
        "<b>Поиск преимущества</b>",
        f"Кандидатов {payload.get('candidates', 0)}. Отвергнуто {payload.get('rejected', 0)}. "
        f"Это не подтверждённая прибыль. Плечо 1.{closed}",
    ]
    for item in studies:
        decision = item.get("decision") or {}
        confirm = item.get("confirm") or {}
        annual = confirm.get("annualized")
        annual_text = "нет" if annual is None else f"{100 * float(annual):.1f}%"
        sharpe = confirm.get("sharpe")
        sharpe_text = "нет" if sharpe is None else f"{float(sharpe):.2f}"
        drawdown = confirm.get("max_drawdown")
        drawdown_text = "нет" if drawdown is None else f"{100 * float(drawdown):.1f}%"
        lines.append(
            f"{esc(item.get('name'))}: {esc(decision.get('reason') or 'нет решения')}. "
            f"Подтверждающая половина, после комиссии, funding и 1 bp проскальзывания: "
            f"годовых {annual_text}, Sharpe {sharpe_text}, просадка {drawdown_text}."
        )
    lines.append("Holdout и validation этим снимком не оценивались.")
    return lines


def _calendar_left(started, moment: datetime, days: int) -> str:
    if started is None:
        return "нет данных"
    end = datetime.fromtimestamp(int(started), DUBAI) + timedelta(days=int(days))
    left = (end - moment).total_seconds()
    if left <= 0:
        return "срок вышел"
    return duration_hm(left)


def nearest_decision(facts: dict) -> str:
    """Earliest registered gate still ahead. Checkpoints of 1–48 hours are not decisions."""
    moment = facts.get("now") or datetime.now(DUBAI)
    found = []
    started = facts.get("research_started")
    if started:
        origin = datetime.fromtimestamp(int(started), DUBAI)
        found.append((origin + timedelta(days=14), "14 суток Max Trade"))
        found.append((origin + timedelta(days=90), "90 суток ликвидаций"))
    first = facts.get("poly_first_unix")
    if first:
        found.append((datetime.fromtimestamp(float(first), DUBAI) + timedelta(days=14), "14 суток Polymarket MS-60"))
    end = (facts.get("quality_outlook") or {}).get("end")
    if end:
        found.append((datetime.fromtimestamp(int(end), DUBAI), "конец окна качества"))
    for row in facts.get("quality_windows") or []:
        name = str(row.get("name") or "")
        if row.get("due_reached") or not name.endswith("14d") or not row.get("due"):
            continue
        try:
            found.append((datetime.fromisoformat(str(row["due"])), f"окно {name}"))
        except ValueError:
            continue
    origin = facts.get("ms300_census_origin") or {}
    if origin.get("t"):
        found.append((datetime.fromtimestamp(float(origin["t"]) + 86400, DUBAI), "суточная перепись MS-300-v2"))
    future = [(when, label) for when, label in found if when > moment]
    if not future:
        return "нет данных" if not found else "зарегистрированные сроки уже прошли, оценка не открывается"
    when, label = min(future, key=lambda item: item[0])
    return f"{stamp(when)} · {label}. Оценка до этой даты не открывается."


def digest_lines(facts: dict) -> list[str]:
    """Lead of the daily note. Figures already in the snapshot; nothing is scored here."""
    confirmed = facts.get("confirmed_profitable")
    confirmed_text = "нет данных" if confirmed is None else str(len(confirmed))
    explore = facts.get("explore") or {}
    if "candidates" not in explore:
        candidate_text = "нет данных"
        rejected_text = "нет данных"
    else:
        candidate_text = str(explore.get("candidates"))
        rejected_text = str(explore.get("rejected"))
    lines = [
        "<b>Сводка</b>",
        f"Подтверждённых прибыльных стратегий: {esc(confirmed_text)}. Незавершённые исследования не оценивались.",
        f"Кандидатов: {esc(candidate_text)}. Отвергнуто: {esc(rejected_text)}.",
    ]
    paper = facts.get("paper")
    if not paper:
        lines.append("Бумажный PnL: снимок недоступен")
    else:
        for name, title in MAIN.items():
            book = paper.get(name) or {}
            day = (facts.get("day_pnl") or {}).get(name)
            day_text = "нет данных" if not day else f"{money(day[0])} ({day[1]})"
            lines.append(
                f"{esc(title)}: реал. {money(book.get('realized_pnl'))} · "
                f"нереализ. {money(book.get('unrealized_pnl'))} · "
                f"закрытия за 24 ч {day_text}"
            )
    lines.append("Прогресс. Число вёдер — порог накопления, не доказанная независимость.")
    items = facts.get("hypotheses")
    moment = facts.get("now") or datetime.now(DUBAI)
    if not items:
        lines.append("гипотезы Max Trade: снимок недоступен")
    else:
        for name in HORIZONS:
            item = items.get(name) or {}
            buckets = item.get("buckets")
            need = item.get("need", READY_EVENTS)
            days = item.get("ready_days", ready_days(name))
            lines.append(
                f"{esc(HYPOTHESIS_NAMES.get(name, name))}: вёдра "
                f"{'нет данных' if buckets is None else buckets}/{need} · "
                f"календарь {_calendar_left(facts.get('research_started'), moment, days)} · "
                f"число и срок {flag(item.get('ready'))}"
            )
    protocols = {row.get("protocol_version"): row for row in ((facts.get("polymarket") or {}).get("protocols") or [])}
    ms60 = protocols.get("ms-60")
    if not ms60:
        lines.append("MS-60: снимок недоступен")
    else:
        effective = ms60.get("effective_sample_size")
        elapsed = ms60.get("calendar_days")
        effective_text = "нет данных" if effective is None else f"{float(effective):.2f}"
        elapsed_text = "нет данных" if elapsed is None else f"{float(elapsed):.1f}/14 сут"
        left_text = "нет данных" if elapsed is None else duration_hm(max(0.0, 14 - float(elapsed)) * 86400)
        lines.append(
            f"MS-60: эфф. выборка {effective_text} · календарь {elapsed_text} · осталось {left_text}. "
            "Оценка не открыта."
        )
    lines.append(f"Ближайшее решение: {nearest_decision(facts)}")
    lines.append("<b>Критические неисправности</b>")
    lines.extend(attention_lines(facts))
    return lines


def hypothesis_lines(facts: dict) -> list[str]:
    items = facts.get("hypotheses")
    if not items:
        return ["гипотезы Max Trade: снимок недоступен"]
    lines = ["Число вёдер — порог накопления, не доказанная независимость."]
    for name in HORIZONS:
        item = items.get(name) or {}
        buckets = item.get("buckets")
        need = item.get("need", READY_EVENTS)
        quantitative = None if buckets is None else int(buckets) >= int(need)
        lines.append(
            f"{esc(HYPOTHESIS_NAMES.get(name, name))}: вёдра "
            f"{'нет данных' if buckets is None else buckets}/{need} · "
            f"порог числа {flag(quantitative)} · "
            f"срок {item.get('ready_days', ready_days(name))} сут · "
            f"число и срок {flag(item.get('ready'))}"
        )
    lines.append(
        "Оценка закрыта. Окно до 24 декабря 2026, 14:38 Asia/Dubai, математически не проходит порог 95%. "
        "Критерий не изменён. Если окно не пройдено, оценка не открывается сама. Доходность не считалась."
    )
    outlook = facts.get("quality_outlook") or {}
    if outlook.get("start"):
        share = outlook.get("fresh_share")
        share_text = "ещё нет секунд" if share is None else f"{100 * float(share):.1f}%"
        reachable = "да" if outlook.get("reachable") else "нет"
        missing = outlook.get("missing_seconds")
        missing_text = "нет данных" if missing is None else str(missing)
        end = outlook.get("end")
        end_text = "нет данных" if end is None else stamp(datetime.fromtimestamp(int(end), DUBAI))
        lines.append(
            f"Окно {stamp(datetime.fromtimestamp(int(outlook['start']), DUBAI))} — {end_text}. "
            f"Свежесть BTC {share_text}. Порог 95% достижим: {reachable}."
        )
        unfresh = outlook.get("unfresh_seconds")
        budget = outlook.get("unfresh_budget")
        allowed = outlook.get("allowed_unfresh")
        stale = outlook.get("stale_seconds")
        if unfresh is not None and budget is not None and allowed is not None:
            lines.append(
                f"Нет строки {missing_text} с. Записано без свежести "
                f"{'нет данных' if stale is None else stale} с. "
                f"Бюджет несвежих израсходован {unfresh:.0f} с, осталось {duration_hm(budget)} "
                f"из {duration_hm(allowed)}."
            )
        required = outlook.get("required_remainder")
        ceiling = outlook.get("ceiling_share")
        ceiling_text = "нет данных" if ceiling is None else f"{100 * float(ceiling):.1f}%"
        required_text = "нет данных" if required is None else f"{100 * float(required):.1f}%"
        last_fresh = outlook.get("last_fresh_unix")
        last_text = "нет" if last_fresh is None else stamp(datetime.fromtimestamp(float(last_fresh), DUBAI))
        lines.append(
            f"Оставшемуся периоду нужна свежесть {required_text}. Потолок {ceiling_text}. "
            f"Последняя валидная котировка BTC: {last_text}."
        )
        lines.append(
            "Разрыв сбора и отметки глубины, сделок и ликвидаций в бюджет BTC не прибавляются: "
            "пропуск строки и несвежая строка уже посчитаны один раз."
        )
        lines.append(
            "Задержка получения относительно биржевого времени, последняя минутная отметка, мс: "
            f"p50 {outlook.get('gateway_p50')} · p95 {outlook.get('gateway_p95')} · "
            f"p99 {outlook.get('gateway_p99')}."
        )
        below = outlook.get("symbols_below_95") or []
        shown = ", ".join(esc(name) for name in below[:12])
        extra = "" if len(below) <= 12 else f" и ещё {len(below) - 12}"
        weak = "нет" if not below else shown + extra
        lines.append(
            f"Инструментов {len(outlook.get('symbols') or [])}. Ниже 95% свежести: {weak}. "
            "Это диагностика. Ориентир 95% остаётся для BTC и не становится порогом для всех имён."
        )
        gap = outlook.get("gap") or {}
        if gap.get("duration_s") is not None:
            lines.append(
                f"Разрыв окна {gap.get('duration_s')} с, возобновление {esc(gap.get('resume_iso'))}. "
                "Не свежий и не заполнен."
            )
        lines.append(
            "Свежесть стакана до и после 15 декабря 13:42:27 Asia/Dubai сопоставима. "
            "Глубина, сделки, ликвидации, тикер и доступность по sealed_ms до этого момента несопоставимы: "
            "поздняя секунда могла взять сообщение следующей секунды, а sealed_ms не записывался. "
            "После разреза строка доступна алгоритму только с sealed_ms. Старт окна и порог не сдвинуты."
        )
    return lines


def _ms300_line(facts: dict) -> str:
    census = facts.get("ms300_census") or {}
    ends = census.get("unique_ends")
    if ends is None:
        return (
            "MS-300-v2 не запущен. Общий срок даёт 77 событий, Kish 200 при этой группировке недостижим. "
            "Старый ms-300 хранится отдельно."
        )
    fresh = census.get("new_ends")
    arrived = "ещё нет второй отметки" if fresh is None else str(fresh)
    return (
        f"MS-300-v2 не запущен. Общих сроков сейчас {ends}, "
        f"новых с прошлой отметки {arrived}, за границей следующих суток {census.get('beyond_next_day', 0)}. "
        "Kish 200 по одной отметке не объявляется. Старый ms-300 хранится отдельно."
    )


def _poly_gate(row: dict, limit: int | None):
    if limit is None:
        return None
    valid = row.get("valid_observations")
    effective = row.get("effective_sample_size")
    if valid is None or effective is None:
        return None
    return float(valid) >= limit and float(effective) >= limit


def poly_lines(facts: dict) -> list[str]:
    poly = facts.get("polymarket")
    if not poly:
        return ["Polymarket: снимок готовности недоступен"]
    limits = facts.get("poly_limits")
    valid_need = None if not limits else limits[0]
    lines = []
    protocols = {row.get("protocol_version"): row for row in poly.get("protocols") or []}
    for name in ("ms-60", "ms-300"):
        row = protocols.get(name)
        if not row:
            lines.append(f"{name}: нет данных")
            continue
        effective = row.get("effective_sample_size")
        shown = "нет данных" if effective is None else f"{float(effective):.2f}"
        grown = (facts.get("poly_growth") or {}).get(name)
        growth = "нет данных" if grown is None else f"{grown} валидных"
        days = row.get("calendar_days")
        calendar = "нет данных" if days is None else f"{float(days):.1f}/14 сут"
        lines.append(
            f"<b>{name}</b> · эфф. выборка {shown} · "
            f"число {flag(_poly_gate(row, valid_need))} · "
            f"календарь {calendar} · "
            f"готовность {flag(row.get('ready_to_evaluate'))} · "
            f"прирост за окно {growth}"
        )
    lines.append(_ms300_line(facts))
    bins = facts.get("ms60_bins") or {}
    if bins:
        parts = []
        for minutes in (5, 10, 30, 60):
            item = bins.get(str(minutes)) or {}
            score = item.get("kish")
            parts.append(f"{minutes} мин {'нет данных' if score is None else score}")
        lines.append(
            "Диагностика зависимости MS-60, Kish при склейке слотов: " + ", ".join(parts) + ". "
            "Зарегистрированный критерий остаётся пятиминутным слотом."
        )
    lines.extend(_poly_groups("60 с", protocols.get("ms-60", {}).get("by_hypothesis") or [], valid_need))
    lines.extend(_poly_groups("300 с", protocols.get("ms-300", {}).get("by_hypothesis") or [], valid_need))
    known = {"MS01", "MS02", "MS03", "MS04", "MS05", "MS06"}
    for row in poly.get("hypotheses") or []:
        if row.get("hypothesis") in known:
            continue
        lines.append(_poly_hypothesis("протокол", row, valid_need))
    window = facts.get("poly_growth_label")
    if window:
        lines.append(esc(window))
    return lines


def _poly_groups(label: str, rows: list, valid_need: int | None) -> list[str]:
    """Four groups: horizon and book or trades. Repeated names are not separate samples."""
    book_names = {"MS01", "MS02", "MS05", "MS06"}
    trade_names = {"MS03", "MS04"}
    lines = []
    for title, names in (("книга", book_names), ("сделки", trade_names)):
        chosen = [row for row in rows if row.get("hypothesis") in names]
        if not chosen:
            continue
        shown_names = ", ".join(str(row.get("hypothesis")) for row in chosen)
        row = chosen[0]
        effective = row.get("effective_sample_size")
        shown = "нет данных" if effective is None else f"{float(effective):.2f}"
        lines.append(
            f"{label}, {title} ({shown_names}): эфф. {shown} · "
            f"валидных {row.get('valid_observations') if row.get('valid_observations') is not None else 'нет данных'} · "
            f"порог {flag(_poly_gate(row, valid_need))} · "
            f"готовность {flag(row.get('ready_to_evaluate'))}"
        )
    return lines


def _poly_hypothesis(label: str, row: dict, valid_need: int | None) -> str:
    effective = row.get("effective_sample_size")
    shown = "нет данных" if effective is None else f"{float(effective):.2f}"
    return (
        f"{esc(row.get('hypothesis') or 'без имени')} {label}: эфф. {shown} · "
        f"валидных {row.get('valid_observations') if row.get('valid_observations') is not None else 'нет данных'} · "
        f"порог {flag(_poly_gate(row, valid_need))} · "
        f"готовность {flag(row.get('ready_to_evaluate'))}"
    )


def _updated(moment: datetime, unix) -> str:
    if unix is None:
        return "время последнего обновления не записано"
    try:
        stamp_at = datetime.fromtimestamp(float(unix), DUBAI)
    except (TypeError, ValueError, OSError):
        return "время последнего обновления не записано"
    age = (moment - stamp_at).total_seconds()
    text = stamp_at.strftime("%Y-%m-%d %H:%M Asia/Dubai")
    if age > SILENCE_SECONDS:
        return f"{text} · устарел"
    return text


def freshness_lines(facts: dict) -> list[str]:
    moment = facts.get("now") or datetime.now(DUBAI)
    lines = []
    trade_age = facts.get("trade_age_s")
    lines.append(
        f"коллектор Bybit {dot(trade_age, facts.get('trade_up'))} {age_text(trade_age)} · "
        f"обновлён {_updated(moment, facts.get('trade_asof'))}"
    )
    book_age = facts.get("poly_book_age_s")
    lines.append(
        f"книга Polymarket {dot(book_age, facts.get('poly_up'))} {age_text(book_age)} · "
        f"обновлена {_updated(moment, facts.get('poly_book_unix'))}"
    )
    lines.append(f"сканер Polymarket обновлён {_updated(moment, facts.get('scanner_unix'))}")
    seconds = ((facts.get("polymarket") or {}).get("bybit_seconds") or {}).get("symbols") or {}
    newest = None
    if not seconds:
        lines.append("секунды Bybit: нет данных")
    for symbol, item in sorted(seconds.items()):
        age = item.get("age_s")
        usable = item.get("usable_for_horizon_60")
        second = item.get("second")
        if second is not None:
            newest = second if newest is None else max(newest, second)
        lines.append(
            f"{esc(symbol)} {age_text(age)} · для 60 с {flag(usable)} · "
            f"обновлён {_updated(moment, second)}"
        )
    if newest is not None and "устарел" in _updated(moment, newest):
        lines.append("секунды Bybit устарели, цифры не заменялись более свежими")
    minute = (facts.get("polymarket") or {}).get("bybit_freshness") or {}
    if minute.get("samples") is None:
        lines.append("минутный Bybit: нет данных")
    else:
        within5 = minute.get("pct_within_5s")
        within15 = minute.get("pct_within_15s")
        lines.append(
            f"минутный Bybit: ≤5 с {share(within5)}, "
            f"≤15 с {share(within15)}, "
            f"образцов {minute.get('samples')} · "
            f"обновлён {_updated(moment, minute.get('last_sample_unix'))}"
        )
    if facts.get("snapshot_stale"):
        lines.append("локальный снимок устарел, цифры не заменялись")
    return lines


def attention_lines(facts: dict) -> list[str]:
    """Real faults visible in this snapshot. A missing field is not called healthy."""
    moment = facts.get("now") or datetime.now(DUBAI)
    lines = []
    for name, row in (facts.get("collectors") or {}).items():
        age = row.get("age_s")
        title = COLLECTORS.get(name, name)
        if row.get("up") is False:
            lines.append(f"{title}: процесс не найден")
        elif age is not None and age > SILENCE_SECONDS:
            lines.append(f"{title}: нет свежих данных {age_text(age)}")
    seconds = ((facts.get("polymarket") or {}).get("bybit_seconds") or {}).get("symbols") or {}
    newest = None
    for item in seconds.values():
        second = item.get("second")
        if second is not None:
            newest = second if newest is None else max(newest, second)
    if newest is not None and "устарел" in _updated(moment, newest):
        lines.append(f"секунды Bybit устарели: {_updated(moment, newest)}")
    minute = (facts.get("polymarket") or {}).get("bybit_freshness") or {}
    if minute.get("samples") is not None and minute.get("last_sample_unix") is None:
        lines.append("минутный Bybit: время последнего образца не записано")
    elif minute.get("last_sample_unix") is not None and "устарел" in _updated(moment, minute.get("last_sample_unix")):
        lines.append(f"минутный Bybit устарел: {_updated(moment, minute.get('last_sample_unix'))}")
    for view in (facts.get("polymarket") or {}).get("protocols") or []:
        if view.get("protocol_version") != "ms-60":
            continue
        last = view.get("last_signal_unix")
        if last is None:
            continue
        if "устарел" in _updated(moment, last):
            lines.append(f"MS-60: последний сигнал {_updated(moment, last)}")
    ram = (facts.get("resources") or {}).get("mem_available_gb")
    if ram is not None and float(ram) < 1:
        lines.append(f"RAM доступно {float(ram):.2f} ГБ")
    if facts.get("snapshot_stale"):
        lines.append("локальный снимок лаборатории устарел")
    if facts.get("quality_reachable") is False:
        lines.append("порог качества 95% недостижим")
    if not lines:
        return ["текущих неисправностей по этим проверкам нет"]
    return lines


def resource_lines(facts: dict) -> list[str]:
    resources = facts.get("resources") or {}
    load = resources.get("loadavg")
    load_text = "нет данных" if not load else " / ".join(str(item) for item in load[:3])
    ram = resources.get("mem_available_gb")
    disk = resources.get("disk_free_gb")
    trade = facts.get("trade_growth")
    poly = facts.get("poly_growth_bytes")
    if trade is None or poly is None:
        total = "сумма не складывается: нет обеих величин"
    else:
        total = size_text(trade + poly)
    return [
        f"CPU load {esc(load_text)}",
        f"RAM доступно {('нет данных' if ram is None else f'{float(ram):.2f} ГБ')}"
        + (
            " · предыдущей отметки нет"
            if facts.get("ram_previous_gb") is None or ram is None
            else f" · {float(ram) - float(facts['ram_previous_gb']):+.2f} ГБ к прошлой часовой отметке"
        ),
        f"диск свободен {('нет данных' if disk is None else f'{float(disk):.2f} ГБ')}",
        f"данные Max Trade за сутки {size_text(trade)} (каталоги и архив)",
        f"данные Max Poly за сутки {size_text(poly)} (каталог data)",
        f"суммарный прирост {total}",
        _disk_forecast_line(facts),
        _collector_uptime_line(facts),
        _pilot_line(facts),
        *_presence_lines(facts),
        *_incident_lines(facts),
    ]


def _presence_lines(facts: dict) -> list[str]:
    summary = facts.get("presence") or {}
    rows = summary.get("collectors") or []
    if not rows:
        return ["доступность коллекторов: наблюдение ещё не накоплено"]
    lines = []
    for row in rows:
        share = row.get("availability")
        share_text = "нет данных" if share is None else f"{100 * float(share):.1f}%"
        lines.append(
            f"{esc(COLLECTORS.get(row.get('name'), row.get('name')))}: доступность {share_text}, "
            f"простой {duration_hm(row.get('downtime_s'))}"
        )
    lines.append(f"суммарный простой {duration_hm(summary.get('downtime_s'))}")
    return lines


def _incident_lines(facts: dict) -> list[str]:
    summary = facts.get("incidents") or {}
    if not summary:
        return ["инциденты: журнал ещё не ведётся"]
    notes = summary.get("watch_notes") or []
    note_text = "нет" if not notes else "; ".join(str(item) for item in notes[:4])
    return [
        f"инциденты за сутки: {summary.get('opened', 0)}, "
        f"автовосстановлений {summary.get('recoveries', 0)}, "
        f"требуют вмешательства {summary.get('intervention', 0)}, "
        f"коротких восстановленных разрывов {summary.get('short_reconnects', 0)}",
        f"в суточную записку, без отдельного уведомления: {esc(note_text)}",
    ]


def duration_hm(seconds) -> str:
    """Whole hours and minutes. A negative budget means the 95% gate is already closed."""
    try:
        value = int(round(float(seconds)))
    except (TypeError, ValueError):
        return "нет данных"
    sign = "−" if value < 0 else ""
    value = abs(value)
    hours, rem = divmod(value, 3600)
    return f"{sign}{hours} ч {rem // 60} мин"


def _disk_forecast_line(facts: dict) -> str:
    forecast = facts.get("disk_forecast") or {}
    per_day = forecast.get("per_day_gb")
    free = forecast.get("free_gb")
    days = forecast.get("days_remaining")
    if per_day is None or free is None or days is None:
        return "прогноз диска: нет двух отметок за час или прирост не положительный"
    return (
        f"прогноз свободного места: {float(per_day):.2f} ГБ/сут по обеим лабораториям, "
        f"свободно {float(free):.0f} ГБ, хватит на {float(days):.0f} сут"
    )


def _collector_uptime_line(facts: dict) -> str:
    uptime = facts.get("forward_uptime_s")
    recoveries = facts.get("forward_recoveries")
    up_text = "нет отметки старта" if uptime is None else duration_hm(uptime)
    count = "нет данных" if recoveries is None else str(int(recoveries))
    return f"коллектор Bybit работает {up_text}, автоматических восстановлений {count}"


def process_uptime_s(needle: str, now: float, proc: Path = Path("/proc")) -> float | None:
    """Seconds since the process with this command text was started.

    The research epoch stored in status is not this clock. A restart keeps
    that epoch and still starts a new process.
    """
    try:
        ticks = os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError):
        return None
    boot = None
    try:
        for line in (proc / "stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("btime "):
                boot = float(line.split()[1])
                break
    except OSError:
        return None
    if boot is None:
        return None
    try:
        entries = list(proc.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            stat = (entry / "stat").read_text(encoding="utf-8")
        except OSError:
            continue
        if needle not in command:
            continue
        end = stat.rfind(")")
        fields = stat[end + 2:].split() if end >= 0 else []
        if len(fields) < 20:
            continue
        try:
            started = boot + int(fields[19]) / float(ticks)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        return max(0.0, float(now) - started)
    return None


def _pilot_line(facts: dict) -> str:
    pilot = facts.get("ms300_pilot") or {}
    if not pilot:
        return "пилот MS-300-v2: нет отдельного статуса"
    kish = pilot.get("kish")
    events = pilot.get("events_with_valid")
    unique = pilot.get("unique_ends_available")
    missed = pilot.get("missed_observations")
    share = pilot.get("missed_share")
    kish_text = "нет" if kish is None else f"{float(kish):.1f}"
    missed_text = "нет данных" if missed is None else str(int(missed))
    share_text = "нет данных" if share is None else f"{100 * float(share):.0f}%"
    subscribed = pilot.get("subscribed_markets")
    subscribed_text = "нет данных" if subscribed is None else str(int(subscribed))
    return (
        f"пилот MS-300-v2: сроков {unique if unique is not None else 'нет данных'}, "
        f"в подписке {subscribed_text}, событий с наблюдением "
        f"{events if events is not None else 'нет данных'}, Kish {kish_text}, "
        f"пропущено наблюдений {missed_text} ({share_text}). "
        "Это не основная выборка и не доходность."
    )


def stage_lines(facts: dict) -> list[str]:
    lines = []
    for row in facts.get("quality_windows") or []:
        if row.get("due_reached"):
            continue
        lines.append(f"окно качества {esc(row.get('name'))}: {when(row.get('due'))}")
    started = facts.get("research_started")
    if started:
        moment = datetime.fromtimestamp(int(started), DUBAI)
        lines.append(f"14 суток Max Trade: {stamp(moment + timedelta(days=14))}")
        lines.append(f"90 суток ликвидаций: {stamp(moment + timedelta(days=90))}")
    else:
        lines.append("срок Max Trade: нет отметки старта")
    first = facts.get("poly_first_unix")
    if first:
        lines.append(f"14 суток Polymarket: {stamp(datetime.fromtimestamp(float(first), DUBAI) + timedelta(days=14))}")
    else:
        lines.append("срок Polymarket: нет первого наблюдения")
    origin = facts.get("ms300_census_origin") or {}
    if origin.get("t"):
        due = datetime.fromtimestamp(float(origin["t"]) + 86400, DUBAI)
        lines.append(f"суточная перепись MS-300-v2: {stamp(due)}. До неё протокол не запускается.")
    else:
        lines.append("суточная перепись MS-300-v2 ещё не начата. Протокол не запущен.")
    watch = facts.get("stability_watch")
    if watch:
        lines.append(esc(watch))
    socket_watch = facts.get("socket_watch")
    if socket_watch:
        lines.append(esc(socket_watch))
    return lines or ["этапы: нет данных"]


def error_lines(facts: dict) -> list[str]:
    errors = facts.get("errors")
    if errors is None:
        return ["ошибки за сутки: журнал недоступен"]
    if not errors:
        return ["ошибок с отметкой времени за сутки нет"]
    lines = []
    for item in errors[:8]:
        lines.append(esc(item))
    return lines


def collector_lines(facts: dict) -> list[str]:
    rows = facts.get("collectors")
    if rows is None:
        return ["коллекторы: проверка недоступна"]
    lines = []
    for key, title in COLLECTORS.items():
        row = rows.get(key)
        if row is None:
            lines.append(f"⚪ {esc(title)}: нет данных")
            continue
        if row.get("age_s") is None and row.get("up") is True:
            detail = "процесс есть"
        elif row.get("up") is False:
            detail = "процесс не найден"
        else:
            detail = age_text(row.get("age_s"))
        lines.append(f"{dot(row.get('age_s'), row.get('up'))} {esc(title)} · {detail}")
    return lines


def daily_sections(facts: dict) -> list[str]:
    moment = facts.get("now") or datetime.now(DUBAI)
    paper = facts.get("paper") or {}
    stale = bool(facts.get("snapshot_stale")) or facts.get("paper") is None
    header = [
        f"<b>{esc(stamp(moment))}</b>",
        f"{dot(facts.get('trade_age_s'), facts.get('trade_up'))} Max Trade Lab",
        f"{dot(facts.get('poly_book_age_s'), facts.get('poly_up'))} Max Poly Lab",
    ]
    if facts.get("paper") is None:
        header.append("бумажные счета: снимок недоступен")
    header.extend(digest_lines(facts))
    main = []
    for name in MAIN:
        book = None if paper is None else paper.get(name)
        if book is not None and stale:
            book = dict(book)
            book["stale"] = True
        found = (facts.get("day_pnl") or {}).get(name)
        day = found if found is not None else (None, 0)
        prior = (facts.get("prior_close") or {}).get(name)
        main.append(account_block(name, book, day[0], day[1], prior))
    controls = ["<b>Отрицательный контроль</b>"]
    for name in CONTROLS:
        controls.append(control_line(name, None if paper is None else paper.get(name)))
    arb = (facts.get("polymarket") or {}).get("arbitrage") or {}
    after = arb.get("after_all_costs") if facts.get("polymarket") else None
    mm = ((facts.get("polymarket") or {}).get("mm02") or {}).get("depth_confirmed_executions") if facts.get("polymarket") else None
    confirmed = facts.get("confirmed_profitable")
    confirmed_text = "нет данных" if confirmed is None else str(len(confirmed))
    sections = [
        "\n".join(header),
        "\n".join(explore_lines(facts)),
        "\n".join(main),
        "\n".join(controls),
        "<b>Гипотезы Max Trade</b>\n" + "\n".join(hypothesis_lines(facts)),
        "<b>Polymarket</b>\n" + "\n".join(poly_lines(facts)),
        "\n".join([
            "<b>Арбитраж и маркетмейкинг</b>",
            f"после комиссий на валидной книге: {'нет данных' if after is None else after}",
            "Это наблюдение на валидной книге, не подтверждённое исполнение.",
            f"подтверждённых виртуальных исполнений: {'нет данных' if mm is None else mm}",
            "Доходность незавершённых исследований не считалась.",
        ]),
        "<b>Коллекторы</b>\n" + "\n".join(collector_lines(facts)),
        "<b>Ошибки и переподключения за сутки</b>\n" + "\n".join(error_lines(facts)),
        "<b>Свежесть</b>\n" + "\n".join(freshness_lines(facts)),
        "<b>Ресурсы</b>\n" + "\n".join(resource_lines(facts)),
        "<b>Ближайшие этапы</b>\n" + "\n".join(stage_lines(facts)),
        f"<b>Подтверждённых прибыльных стратегий: {esc(confirmed_text)}</b>\n"
        "Незавершённые исследования не оценивались.",
    ]
    return sections


def pack(sections: list[str], limit: int = LIMIT) -> list[str]:
    messages: list[str] = []
    current = ""
    for section in sections:
        block = section.strip()
        if not block:
            continue
        pieces = [block] if len(block) <= limit else _split(block, limit)
        for piece in pieces:
            if current and len(current) + 2 + len(piece) > limit:
                messages.append(current)
                current = piece
            else:
                current = piece if not current else current + "\n\n" + piece
    if current:
        messages.append(current)
    return messages


def _split(block: str, limit: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for line in block.split("\n"):
        if len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            for start in range(0, len(line), limit):
                parts.append(line[start:start + limit])
            continue
        if current and len(current) + 1 + len(line) > limit:
            parts.append(current)
            current = line
        else:
            current = line if not current else current + "\n" + line
    if current:
        parts.append(current)
    return parts


def daily_messages(facts: dict) -> list[str]:
    return pack(daily_sections(facts))


def command_messages(command: str, facts: dict) -> list[str]:
    sections = daily_sections(facts)
    picked = {
        "status": [sections[0], sections[7], sections[9]],
        "pnl": [sections[2], sections[3]],
        "trade": [sections[4]],
        "poly": [sections[5], sections[6]],
        "research": [sections[1], sections[4], sections[5], sections[11], sections[12]],
        "health": [sections[7], sections[8], sections[9], sections[10]],
        "report": sections,
        "errors": [sections[8]],
    }
    if command not in picked:
        names = " ".join(f"/{item}" for item in COMMANDS)
        return [f"Неизвестная команда. Доступны: {names}. Команды только читают данные."]
    return pack(picked[command])


def _remember(state: dict, signature: str, now: float, cooldown: float) -> bool:
    sent = state.setdefault("signatures", {})
    last = sent.get(signature)
    if last is not None and now - float(last) < cooldown:
        return False
    sent[signature] = now
    return True


def plan_alerts(state: dict, obs: dict) -> list[dict]:
    """New monitoring alerts. State is updated and kept across restarts."""
    now = float(obs.get("now") or 0)
    alerts = []
    seen = state.get("paper_seen")
    trades = obs.get("paper_trades") or {}
    if seen is None:
        state["paper_seen"] = {name: [row["key"] for row in rows] for name, rows in trades.items()}
    else:
        for name, rows in trades.items():
            known = set(seen.get(name) or [])
            title = MAIN.get(name, name)
            for row in rows:
                if row["key"] in known:
                    continue
                known.add(row["key"])
                alerts.append({
                    "kind": f"paper_{name}",
                    "html": True,
                    "text": (
                        f"📗 <b>{esc(title)}</b> · {esc(row.get('symbol'))} · {esc(row.get('direction'))}\n"
                        f"PnL после издержек {money(row.get('pnl'))}\n"
                        f"Баланс {plain_money(row.get('equity'))}"
                    ),
                })
            seen[name] = sorted(known)
        state["paper_seen"] = seen
    stops = state.setdefault("stops_sent", [])
    for name, reason in (obs.get("stopped") or {}).items():
        if not reason:
            continue
        signature = f"stop:{name}:{reason}"
        if signature in stops:
            continue
        stops.append(signature)
        alerts.append({
            "kind": "paper_stop",
            "html": True,
            "text": f"🛑 <b>{esc(MAIN.get(name, name))}</b>\nстоп бумажного счёта: {esc(reason)}",
        })
    ready_sent = state.setdefault("poly_ready_sent", [])
    for item in obs.get("poly_ready") or []:
        signature = f"poly:{item.get('protocol')}:{item.get('hypothesis')}"
        if signature in ready_sent:
            continue
        ready_sent.append(signature)
        alerts.append({
            "kind": "poly_ready",
            "html": True,
            "text": (
                f"📗 Гипотеза {esc(item.get('hypothesis'))} {esc(item.get('protocol'))} "
                "прошла порог числа и календарный срок. "
                "Окно качества этим сообщением не закрыто, оценка не открывается. "
                "Доходность не считалась."
            ),
        })
    alerts.extend(_collector_incidents(state, obs.get("collectors"), now))
    alerts.extend(_resource_incidents(state, obs, now))
    _note_short_reconnects(state, obs.get("connection_closes") or [], now)
    _progress_notes(state, obs)
    if obs.get("quality_reachable") is False:
        opened = _open_incident(
            state, "quality", now,
            "🔴 Порог качества 95% больше недостижим. Окно и сроки исследований не сдвинуты.",
        )
        if opened:
            alerts.append(opened)
    elif obs.get("quality_reachable") is True:
        closed = _resolve_incident(state, "quality", now, "🟢 Порог качества 95% снова достижим.")
        if closed:
            alerts.append(closed)
    return alerts


def _open_incident(state: dict, key: str, now: float, text: str, *, phase: str = "detected") -> dict | None:
    incidents = state.setdefault("incidents", {})
    current = incidents.get(key)
    if isinstance(current, dict) and current.get("phase") in ("detected", "recovering", "intervention"):
        if phase == "intervention" and current.get("phase") != "intervention":
            current["phase"] = "intervention"
            current["worsened"] = now
            return {
                "kind": "incident",
                "html": True,
                "text": text,
                "incident": key,
                "phase": "intervention",
            }
        return None
    incidents[key] = {"phase": phase, "opened": now}
    return {"kind": "incident", "html": True, "text": text, "incident": key, "phase": phase}


def _resolve_incident(state: dict, key: str, now: float, text: str) -> dict | None:
    current = state.setdefault("incidents", {}).get(key)
    if not isinstance(current, dict) or current.get("phase") == "resolved":
        return None
    current["phase"] = "resolved"
    current["resolved"] = now
    return {"kind": "incident", "html": True, "text": text, "incident": key, "phase": "resolved"}


def _collector_incidents(state: dict, collectors, now: float) -> list[dict]:
    if not isinstance(collectors, dict):
        return []
    alerts = []
    for name, row in collectors.items():
        if not isinstance(row, dict):
            continue
        title = COLLECTORS.get(name, name)
        key = f"collector:{name}"
        age = row.get("age_s")
        missing = row.get("up") is False
        stale = age is not None and float(age) > SILENCE_SECONDS
        if missing:
            opened = _open_incident(
                state, key, now,
                f"🔴 <b>{esc(title)}</b>\nпроцесс не найден. Требуется вмешательство.",
                phase="intervention",
            )
            if opened:
                alerts.append(opened)
            continue
        if stale:
            opened = _open_incident(
                state, key, now,
                f"🔴 <b>{esc(title)}</b>\nнет свежих данных {age_text(age)}. Это потеря данных.",
            )
            if opened:
                alerts.append(opened)
            continue
        closed = _resolve_incident(state, key, now, f"🟢 <b>{esc(title)}</b>\nданные снова идут")
        if closed:
            alerts.append(closed)
    return alerts


def _resource_incidents(state: dict, obs: dict, now: float) -> list[dict]:
    alerts = []
    ram = obs.get("ram_gb")
    if ram is not None and float(ram) < 1:
        opened = _open_incident(state, "ram", now, f"🔴 Доступная память меньше 1 ГБ: {float(ram):.2f} ГБ.")
        if opened:
            alerts.append(opened)
    elif ram is not None:
        closed = _resolve_incident(state, "ram", now, f"🟢 Память снова доступна: {float(ram):.2f} ГБ.")
        if closed:
            alerts.append(closed)
    disk = obs.get("disk_free_gb")
    if disk is not None and float(disk) < 50:
        opened = _open_incident(state, "disk", now, f"🔴 Свободный диск меньше 50 ГБ: {float(disk):.2f} ГБ.")
        if opened:
            alerts.append(opened)
    elif disk is not None:
        closed = _resolve_incident(state, "disk", now, f"🟢 Свободный диск снова выше 50 ГБ: {float(disk):.2f} ГБ.")
        if closed:
            alerts.append(closed)
    return alerts


def _note_short_reconnects(state: dict, rows: list, now: float) -> None:
    """Recovered socket closes stay in the daily note. They are not a new incident."""
    seen = state.setdefault("reconnect_seen", [])
    known = set(seen)
    for row in rows:
        if not row.get("recovered"):
            continue
        moment = row.get("t")
        if moment is None:
            continue
        key = f"{row.get('code')}:{moment}"
        if key in known:
            continue
        known.add(key)
        seen.append(key)
    state["reconnect_seen"] = [item for item in seen if _reconnect_recent(item, now)]


def _reconnect_recent(key: str, now: float) -> bool:
    moment = key.rsplit(":", 1)[-1]
    try:
        return now - float(moment) <= 86400
    except ValueError:
        return False


def _collector_live(obs: dict, name: str) -> bool:
    collectors = obs.get("collectors")
    if not isinstance(collectors, dict) or name not in collectors:
        return True
    row = collectors.get(name) or {}
    if row.get("up") is False:
        return False
    age = row.get("age_s")
    return age is None or float(age) <= SILENCE_SECONDS


def _progress_notes(state: dict, obs: dict) -> None:
    """Known limits stay in the daily note. They are not separate alerts.

    A collector that is down is already an incident. Silence shorter than
    fifteen minutes is the natural end of a five-minute slot. A flat effective
    size while the same events keep arriving is the sample ceiling.
    """
    progress = obs.get("progress")
    if not isinstance(progress, dict):
        state["watch_notes"] = []
        return
    now = float(obs.get("now") or 0)
    track = state.setdefault("progress_track", {})
    lines: list[tuple[str, str]] = []
    missing = [str(item) for item in (progress.get("missing_instruments") or []) if item]
    poly_live = _collector_live(obs, "poly-iter10")
    for view in progress.get("protocols") or []:
        if not isinstance(view, dict):
            continue
        name = str(view.get("protocol") or "")
        if not name:
            continue
        slot = track.setdefault(name, {})
        signal = _num(view.get("last_signal"))
        age = None if signal is None else max(0.0, now - signal)
        if poly_live and age is not None and age > SILENCE_SECONDS:
            slot.setdefault("signal_stall_since", now)
            if now - float(slot["signal_stall_since"]) >= STALL_SECONDS:
                if missing and name == "ms-60":
                    detail = "каталог не видит " + ", ".join(missing)
                else:
                    detail = "коллектор работает, новых сигналов нет"
                lines.append((
                    f"signals:{name}",
                    f"{name}: {detail}, {age_text(age)}. Это дольше паузы в конце слота, не тишина рынка.",
                ))
        else:
            slot.pop("signal_stall_since", None)
        valid = _num(view.get("valid"))
        signals = _num(view.get("signals"))
        if valid is None or signals is None or slot.get("valid") is None:
            slot["valid"] = valid
            slot["signals"] = signals
            slot.pop("valid_stall_since", None)
        elif valid == slot.get("valid") and signals > float(slot.get("signals") or 0):
            slot.setdefault("valid_stall_since", now)
            if now - float(slot["valid_stall_since"]) >= STALL_SECONDS:
                lines.append((
                    f"valid:{name}",
                    f"{name}: сигналы продолжают приходить, валидные наблюдения не растут {age_text(now - float(slot['valid_stall_since']))}.",
                ))
        else:
            slot["valid"] = valid
            slot["signals"] = signals
            slot.pop("valid_stall_since", None)
        events = _num(view.get("events"))
        effective = _num(view.get("effective"))
        if slot.get("events") is None or slot.get("effective") is None or slot.get("ceiling_valid") is None:
            slot["events"] = events
            slot["effective"] = effective
            slot["ceiling_valid"] = valid
        elif (
            events == slot.get("events")
            and effective is not None
            and abs(effective - float(slot["effective"])) < 0.05
        ):
            if events is not None and valid is not None and valid - float(slot["ceiling_valid"]) >= CEILING_ROWS:
                lines.append((
                    f"ceiling:{name}",
                    f"{name}: эффективная выборка стоит на {events:.0f} событиях, валидные строки растут. Это потолок одних и тех же событий, не сбой.",
                ))
        else:
            slot["events"] = events
            slot["effective"] = effective
            slot["ceiling_valid"] = valid
    source = track.setdefault("source", {})
    second_age = _num(progress.get("bybit_second_age_s"))
    if second_age is not None and second_age > SILENCE_SECONDS:
        source.setdefault("since", now)
        if now - float(source["since"]) >= STALL_SECONDS:
            lines.append((
                "source",
                f"Секунды Bybit старше допуска: {age_text(second_age)}. Источник устарел, это не отсутствие сигнала.",
            ))
    else:
        source.pop("since", None)
    trade_age = _num(obs.get("trade_age_s"))
    trade_fresh = trade_age is not None and trade_age <= SILENCE_SECONDS and _collector_live(obs, "forward")
    buckets = progress.get("trade_buckets") if isinstance(progress.get("trade_buckets"), dict) else {}
    book = track.setdefault("buckets", {})
    frozen = []
    for name in progress.get("trade_ready") or []:
        current = _num(buckets.get(name))
        if current is None:
            continue
        held = book.get(name)
        if not isinstance(held, dict) or held.get("buckets") != current:
            book[name] = {"buckets": current, "since": now}
            continue
        if not trade_fresh:
            held["since"] = now
            continue
        if now - float(held["since"]) >= STALL_SECONDS:
            frozen.append(str(name))
    if frozen:
        titles = ", ".join(HYPOTHESIS_NAMES.get(name, name) for name in frozen)
        lines.append((
            "quiet:" + ",".join(frozen),
            f"{titles}: новых вёдер нет, коллектор свежий. Это отсутствие рыночного сигнала, не неисправность.",
        ))
    state["watch_notes"] = [text for _kind, text in lines]


def _csv_rows(path: Path) -> list[dict]:
    import csv
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _age(now: float, moment) -> float | None:
    if moment is None:
        return None
    try:
        return max(0.0, now - float(moment))
    except (TypeError, ValueError):
        return None


def runtime_observation(research: Path, now: float, collectors: dict | None) -> dict:
    """Light facts for alerts. Does not score research."""
    trades = {}
    stopped = {}
    for name in MAIN:
        rows = _csv_rows(research / "paper" / name / "trades.csv")
        state = _load(research / "paper" / name / "state.json") or {}
        trades[name] = [{
            "key": trade_key(row),
            "symbol": row.get("symbol"),
            "direction": direction_label(row.get("direction")),
            "pnl": None if row.get("pnl") in (None, "") else float(row["pnl"]),
            "equity": None if row.get("equity") in (None, "") else float(row["equity"]),
        } for row in rows]
        stopped[name] = state.get("stopped")
    closes = []
    gap_path = POLY_ROOT / "data" / "iter10" / "gaps.jsonl"
    for row in _tail_rows(gap_path):
        if row.get("class") != "connection_lost" or row.get("duration_s") is None:
            continue
        start = row.get("start_unix")
        if start is None or now - float(start) > REPEAT_WINDOW:
            continue
        closes.append({
            "code": row.get("close_code"),
            "t": float(start),
            "recovered": row.get("book_restored_unix") is not None or row.get("end_unix") is not None,
        })
    poly_ready = []
    day = datetime.fromtimestamp(now, DUBAI).strftime("%Y-%m-%d")
    readiness = _load(POLY_ROOT / "data" / "iter10" / f"readiness-{day}.json") or {}
    for view in readiness.get("protocols") or []:
        if view.get("ready_to_evaluate"):
            poly_ready.append({"hypothesis": view.get("protocol_version"), "protocol": view.get("protocol_version")})
        for item in view.get("by_hypothesis") or []:
            if item.get("ready_to_evaluate"):
                poly_ready.append({"hypothesis": item.get("hypothesis"), "protocol": view.get("protocol_version")})
    status = _load(research / "forward" / "status.json") or {}
    mem = _mem_available()
    usage = _disk_free(research)
    return {
        "now": now,
        "day": day,
        "paper_trades": trades,
        "stopped": stopped,
        "connection_closes": closes,
        "collectors": collectors,
        "poly_ready": poly_ready,
        "ram_gb": mem,
        "disk_free_gb": usage,
        "trade_age_s": _age(now, status.get("asof")),
        "progress": _progress_snapshot(research, readiness),
        "quality_reachable": _quality_reachable(research, now),
    }


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _progress_snapshot(research: Path, readiness: dict) -> dict:
    protocols = []
    for view in readiness.get("protocols") or []:
        if not isinstance(view, dict):
            continue
        protocols.append({
            "protocol": view.get("protocol_version"),
            "signals": view.get("signals"),
            "valid": view.get("valid_observations"),
            "effective": view.get("effective_sample_size"),
            "events": view.get("independent_events"),
            "last_signal": view.get("last_signal_unix"),
        })
    ages = []
    symbols = ((readiness.get("bybit_seconds") or {}).get("symbols") or {})
    if isinstance(symbols, dict):
        for item in symbols.values():
            if isinstance(item, dict):
                age = _num(item.get("age_s"))
                if age is not None:
                    ages.append(age)
    poly_status = _load(POLY_ROOT / "data" / "iter10" / "status.json") or {}
    latest = _load(research / "forward" / "reports" / "latest.json") or {}
    buckets = {}
    ready = []
    for name, row in (latest.get("hypotheses") or {}).items():
        if not isinstance(row, dict):
            continue
        buckets[name] = row.get("buckets")
        if row.get("ready") is True:
            ready.append(name)
    return {
        "protocols": protocols,
        "missing_instruments": list(poly_status.get("missing_instruments") or []),
        "bybit_second_age_s": max(ages) if ages else None,
        "trade_buckets": buckets,
        "trade_ready": ready,
    }


def _quality_reachable(research: Path, now: float):
    try:
        from research.quality_horizon import prospective_outlook
        view = prospective_outlook(research, int(now))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(view, dict) or "reachable" not in view:
        return None
    return bool(view["reachable"])


def record_presence(research: Path, now: float, collectors: dict | None) -> None:
    """One row per collector. The file keeps a day, not the whole history."""
    if not isinstance(collectors, dict):
        return
    path = research / "forward" / "presence.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for name, row in collectors.items():
            if not isinstance(row, dict):
                continue
            handle.write(json.dumps({
                "t": now,
                "name": name,
                "up": row.get("up"),
                "age_s": row.get("age_s"),
            }) + "\n")
    try:
        if path.stat().st_size > 2_000_000:
            kept = [
                row for row in _tail_rows(path, 2_000_000)
                if row.get("t") is not None and now - float(row["t"]) <= 86400
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in kept), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return


def _presence_summary(research: Path, now: float) -> dict:
    path = research / "forward" / "presence.jsonl"
    grouped: dict[str, list] = {}
    for row in _tail_rows(path, 2_000_000):
        moment = row.get("t")
        name = row.get("name")
        if moment is None or not name or now - float(moment) > 86400:
            continue
        grouped.setdefault(str(name), []).append(row)
    collectors = []
    downtime = 0.0
    for name, rows in grouped.items():
        rows.sort(key=lambda item: float(item["t"]))
        down = 0.0
        fresh = 0
        for index, row in enumerate(rows):
            age = row.get("age_s")
            ok = row.get("up") is not False and (age is None or float(age) <= SILENCE_SECONDS)
            if ok:
                fresh += 1
            if index + 1 >= len(rows):
                continue
            span = min(180.0, max(0.0, float(rows[index + 1]["t"]) - float(row["t"])))
            if not ok:
                down += span
        downtime += down
        collectors.append({
            "name": name,
            "availability": None if not rows else fresh / len(rows),
            "downtime_s": down,
        })
    collectors.sort(key=lambda item: str(item["name"]))
    return {"collectors": collectors, "downtime_s": downtime}


def _incident_summary(research: Path, now: float) -> dict:
    payload = _load(research / "forward" / "notify.json") or {}
    incidents = payload.get("incidents") or {}
    opened = 0
    intervention = 0
    for item in incidents.values():
        if not isinstance(item, dict):
            continue
        moment = item.get("opened")
        if moment is not None and now - float(moment) <= 86400:
            opened += 1
        if item.get("phase") == "intervention":
            intervention += 1
    return {
        "opened": opened,
        "recoveries": _forward_recoveries(research),
        "intervention": intervention,
        "short_reconnects": len(payload.get("reconnect_seen") or []),
        "watch_notes": list(payload.get("watch_notes") or []),
    }


def _stability_watch() -> str | None:
    payload = _load(_snapshot_dir(Path("/home/flugegeheimen/max_trade/user_data/research")) / "stability-watch.json")
    if not payload or payload.get("started") is None:
        return None
    try:
        moment = datetime.fromtimestamp(float(payload["started"]), DUBAI)
    except (TypeError, ValueError, OSError):
        return None
    return (
        f"техническое наблюдение 48 ч с {stamp(moment)}. "
        "Это не окно качества и не сдвигает сроки исследований."
    )


def _socket_watch() -> str | None:
    payload = _load(_snapshot_dir(Path("/home/flugegeheimen/max_trade/user_data/research")) / "socket-stability-watch.json")
    if not payload or payload.get("started") is None:
        return None
    try:
        moment = datetime.fromtimestamp(float(payload["started"]), DUBAI)
    except (TypeError, ValueError, OSError):
        return None
    return (
        f"наблюдение сокета Polymarket 48 ч с {stamp(moment)}. "
        "Оно отдельно от технического наблюдения и не сдвигает окна качества."
    )


def _mem_available():
    path = Path("/proc/meminfo")
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key == "MemAvailable":
                return int(rest.strip().split()[0]) / 1024 / 1024
    except OSError:
        return None
    return None


def _disk_free(path: Path):
    import shutil
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except OSError:
        return None


def _monitor_prior(research: Path, now: float) -> dict:
    path = research / "forward" / "monitor_samples.jsonl"
    rows = [row for row in _rows(path)]
    prior = [row for row in rows if row.get("t") is not None and now - float(row["t"]) >= 86400 * 0.8]
    if not prior:
        return {}
    return max(prior, key=lambda row: row["t"])


def _poly_observation_growth(now: float) -> tuple[dict, str | None]:
    path = POLY_ROOT / "data" / "iter10" / "observations.jsonl"
    if not path.exists():
        return {}, "прирост Polymarket: журнал наблюдений недоступен"
    counts = {"ms-60": 0, "ms-300": 0}
    earliest = None
    latest = None
    for row in _rows(path):
        moment = row.get("signal_receive")
        if moment is None:
            continue
        moment = float(moment)
        earliest = moment if earliest is None else min(earliest, moment)
        latest = moment if latest is None else max(latest, moment)
        if now - moment > 86400 or not row.get("valid"):
            continue
        horizon = row.get("horizon_seconds")
        key = "ms-60" if horizon == 60 else "ms-300" if horizon == 300 else None
        if key:
            counts[key] += 1
    if earliest is None:
        return counts, "прирост Polymarket: в журнале нет времени сигнала"
    if now - earliest < 86400 * 0.8:
        start = datetime.fromtimestamp(earliest, DUBAI)
        return counts, f"окно прироста короче суток: журнал с {stamp(start)}"
    return counts, None


def _samples(research: Path) -> list[dict]:
    path = research / "forward" / "disk_samples.jsonl"
    return [row for row in _rows(path)]


def _kish(counts: dict) -> float:
    values = [int(value) for value in counts.values() if int(value) > 0]
    if not values:
        return 0.0
    return (sum(values) ** 2) / sum(value * value for value in values)


def _ms60_bins() -> dict:
    """Kish if neighboring slots are glued. The registered cluster stays five minutes."""
    path = POLY_ROOT / "data" / "iter10" / "observations.jsonl"
    groups = {5: {}, 10: {}, 30: {}, 60: {}}
    if not path.exists():
        return {}
    for row in _rows(path):
        if row.get("protocol") != "ms-60" or row.get("valid") is not True:
            continue
        cluster = str(row.get("event_cluster") or "")
        if not cluster.startswith("slot:"):
            continue
        try:
            end = int(cluster.split(":", 1)[1])
        except ValueError:
            continue
        for minutes, store in groups.items():
            key = end // (minutes * 60)
            store[key] = int(store.get(key) or 0) + 1
    return {
        str(minutes): {"events": len(store), "kish": round(_kish(store), 2)}
        for minutes, store in groups.items()
    }


def _quality_outlook(research: Path, now: int) -> dict:
    from research.quality_horizon import last_btc_row, prospective_outlook
    try:
        view = prospective_outlook(research, now)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return {}
    day = datetime.fromtimestamp(now, ZoneInfo("UTC")).strftime("%Y-%m-%d")
    try:
        row = last_btc_row(research / "forward" / "state" / f"{day}.jsonl.gz")
    except (OSError, ValueError, TypeError):
        row = None
    if isinstance(row, dict) and row.get("fresh") is True and row.get("t") is not None:
        view["last_fresh_unix"] = int(row["t"])
    else:
        view["last_fresh_unix"] = None
    return view


def _disk_forecast(samples: list[dict]) -> dict:
    from research.forward_report import disk_forecast
    try:
        return disk_forecast(list(samples)[-48:]) or {}
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return {}


def _forward_recoveries(research: Path) -> int:
    payload = _load(research / "forward" / "restart_state.json") or {}
    try:
        return int(payload.get("forward_recoveries") or 0)
    except (TypeError, ValueError):
        return 0


def _snapshot_dir(research: Path) -> Path:
    relative = (research / ".." / ".." / "research" / "snapshots").resolve()
    if (relative / "explore-reset.json").exists():
        return relative
    return Path("/home/flugegeheimen/max_trade/research/snapshots")


def _explore_snapshot(research: Path) -> dict:
    folder = _snapshot_dir(research)
    loaded = []
    for name in ("explore-reset.json", "explore-mechanisms.json"):
        payload = _load(folder / name)
        if payload:
            loaded.append(payload)
    if not loaded:
        return {}
    studies = []
    for payload in loaded:
        for item in payload.get("studies") or []:
            if not isinstance(item, dict):
                continue
            studies.append({
                "name": item.get("name"),
                "decision": item.get("decision") or {},
                "confirm": item.get("confirm") or {},
            })
    return {
        "candidates": sum(int(payload.get("candidates") or 0) for payload in loaded),
        "rejected": sum(int(payload.get("rejected") or 0) for payload in loaded),
        "studies": studies,
        "stage_closed": len(loaded) == 2,
    }


def _ms300_pilot() -> dict:
    payload = _load(POLY_ROOT / "data" / "ms300-v2-pilot" / "status.json") or {}
    if not payload:
        return {}
    return {
        "kish": payload.get("kish"),
        "events_with_valid": payload.get("events_with_valid"),
        "unique_ends_available": payload.get("unique_ends_available"),
        "subscribed_markets": payload.get("subscribed_markets"),
        "missed_observations": payload.get("missed_observations"),
        "missed_share": payload.get("missed_share"),
        "main_sample": False,
    }


def _ms300_census_origin(research: Path) -> dict:
    from research.catalog_census import census_origin
    try:
        return census_origin(research)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return {}


def _ms300_census(research: Path) -> dict:
    from research.catalog_census import latest_census
    try:
        return latest_census(research)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return {}


def _previous_ram(research: Path):
    """Latest stored free-memory mark. The reader yields rows, so it is not reversed."""
    last = None
    for row in _rows(research / "forward" / "monitor_samples.jsonl"):
        if row.get("mem_available_gb") is not None:
            last = row.get("mem_available_gb")
    return last


def report_facts(research: Path, now: float | None = None, collectors: dict | None = None) -> dict:
    moment = datetime.fromtimestamp(now, DUBAI) if now else datetime.now(DUBAI)
    unix = moment.timestamp()
    latest = _load(research / "forward" / "reports" / "latest.json")
    generated = None
    if latest and latest.get("generated_at"):
        try:
            generated = datetime.fromisoformat(latest["generated_at"])
        except ValueError:
            generated = None
    stale = generated is None or abs((moment - generated.astimezone(DUBAI)).total_seconds()) > SILENCE_SECONDS
    paper = None if latest is None else latest.get("paper")
    day_pnl = {}
    if paper is not None:
        for name in list(MAIN) + list(CONTROLS):
            rows = _csv_rows(research / "paper" / name / "trades.csv")
            day_pnl[name] = closed_pnl_since(rows, unix - 86400)
    prior = _monitor_prior(research, unix)
    prior_close = {}
    for name, item in (prior.get("close") or {}).items():
        prior_close[name] = item
    status = _load(research / "forward" / "status.json") or {}
    poly_status = _load(POLY_ROOT / "data" / "iter10" / "status.json") or {}
    scanner = _load(POLY_ROOT / "data" / "iter5" / "live" / "status.json") or {}
    growth, growth_label = _poly_observation_growth(unix)
    errors = _day_errors(research, unix)
    limits = poly_limits()
    samples = _samples(research)
    polymarket = None if latest is None else latest.get("polymarket")
    first = None
    if polymarket:
        for view in polymarket.get("protocols") or []:
            if view.get("first_signal_unix"):
                first = view.get("first_signal_unix")
                break
    return {
        "now": moment,
        "paper": paper,
        "hypotheses": None if latest is None else latest.get("hypotheses"),
        "polymarket": polymarket,
        "resources": None if latest is None else latest.get("resources"),
        "quality_windows": None if latest is None else latest.get("quality_windows"),
        "snapshot_stale": bool(latest is None or stale),
        "day_pnl": day_pnl,
        "prior_close": prior_close,
        "trade_growth": growth_bytes(samples, unix, "bytes"),
        "poly_growth_bytes": growth_bytes(samples, unix, "poly_bytes"),
        "poly_growth": growth,
        "poly_growth_label": growth_label,
        "poly_limits": limits,
        "errors": errors,
        "collectors": collectors,
        "research_started": status.get("started"),
        "poly_first_unix": first,
        "trade_age_s": _age(unix, status.get("asof")),
        "trade_asof": status.get("asof"),
        "trade_up": None if not collectors else (collectors.get("forward") or {}).get("up"),
        "poly_book_age_s": _age(unix, poly_status.get("last_book_receive")),
        "poly_book_unix": poly_status.get("last_book_receive"),
        "poly_up": None if not collectors else (collectors.get("poly-iter10") or {}).get("up"),
        "scanner_age_s": _age(unix, scanner.get("asof_unix")),
        "scanner_unix": scanner.get("asof_unix"),
        "confirmed_profitable": [],
        "quality_outlook": _quality_outlook(research, int(unix)),
        "ram_previous_gb": _previous_ram(research),
        "ms60_bins": _ms60_bins(),
        "ms300_census": _ms300_census(research),
        "ms300_census_origin": _ms300_census_origin(research),
        "disk_forecast": _disk_forecast(samples),
        "forward_uptime_s": process_uptime_s("research.forward_recorder", unix),
        "forward_recoveries": _forward_recoveries(research),
        "ms300_pilot": _ms300_pilot(),
        "explore": _explore_snapshot(research),
        "presence": _presence_summary(research, unix),
        "incidents": _incident_summary(research, unix),
        "quality_reachable": _quality_reachable(research, unix),
        "stability_watch": _stability_watch(),
        "socket_watch": _socket_watch(),
    }


def _day_errors(research: Path, now: float) -> list[str]:
    lines = []
    counts: dict[str, int] = {}
    restored = 0
    total = 0
    for row in _rows(POLY_ROOT / "data" / "iter10" / "gaps.jsonl"):
        if row.get("class") != "connection_lost" or row.get("duration_s") is None:
            continue
        start = row.get("start_unix")
        if start is None or now - float(start) > 86400:
            continue
        total += 1
        code = str(row.get("close_code") or "без кода")
        counts[code] = counts.get(code, 0) + 1
        if row.get("book_restored_unix") is not None:
            restored += 1
    if total:
        rendered = ", ".join(f"{code}: {count}" for code, count in sorted(counts.items()))
        lines.append(f"Polymarket, закрытия с длительностью: {total} ({rendered}), книг восстановлено {restored}")
    external_err: dict[str, int] = {}
    external_n: dict[str, int] = {}
    available = False
    for row in _rows(POLY_ROOT / "data" / "iter10" / "external.jsonl"):
        available = True
        moment = row.get("receive_unix")
        if moment is None or now - float(moment) > 86400:
            continue
        source = str(row.get("source") or "источник")
        external_n[source] = external_n.get(source, 0) + 1
        if row.get("ok") is False:
            external_err[source] = external_err.get(source, 0) + 1
    if not available and not (POLY_ROOT / "data" / "iter10" / "external.jsonl").exists():
        lines.append("внешние источники: журнал недоступен")
    for source, count in sorted(external_n.items()):
        err = external_err.get(source, 0)
        percent = 0.0 if count == 0 else 100.0 * err / count
        lines.append(f"{source}: ошибок {err} из {count} ({percent:.1f}%)")
    alert_path = research / "forward" / "alerts.jsonl"
    for row in _rows(alert_path):
        moment = row.get("t")
        if moment is None or now - float(moment) > 86400:
            continue
        kind = str(row.get("kind") or "")
        if kind.startswith("paper"):
            continue
        text = str(row.get("text") or "").split("\n", 1)[0][:180]
        lines.append(f"сторож: {text}")
    status = _load(research / "forward" / "status.json") or {}
    reconnects = status.get("reconnects")
    if isinstance(reconnects, dict):
        lines.append(
            "переподключения коллектора Bybit с запуска процесса, не за сутки: "
            + ", ".join(f"{key} {value}" for key, value in sorted(reconnects.items()))
        )
    return lines


def record_monitor(research: Path, now: float) -> None:
    """Hourly close-equity and bucket snapshot. Used only for the next day's delta."""
    path = research / "forward" / "monitor_samples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        last = [row for row in _rows(path)]
        if last and now - float(last[-1].get("t") or 0) < 3600:
            return
    latest = _load(research / "forward" / "reports" / "latest.json") or {}
    close = {}
    for name, book in (latest.get("paper") or {}).items():
        close[name] = book.get("estimated_liquidation_value")
    buckets = {name: (latest.get("hypotheses") or {}).get(name, {}).get("buckets") for name in HORIZONS}
    resources = latest.get("resources") or {}
    row = {
        "t": int(now),
        "close": close,
        "buckets": buckets,
        "mem_available_gb": resources.get("mem_available_gb"),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
