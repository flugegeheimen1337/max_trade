"""Keep the paper books and collectors running, and send the daily note.

One process. It starts a service only when that service is absent, so a restart
does not create a second copy. A forward collector that is alive but has stopped
receiving quotes is restarted in place, with a pause after repeated attempts.
It does not score the eight hypotheses.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research.forward_report import disk_forecast, write
from research.catalog_census import write_census_if_due
from research.quality_horizon import register_window, write_if_due, write_prospective_if_due
from research.forward_rules import ready_days
from research.telegram_notes import (
    POLY_ROOT,
    chat_allowed,
    daily_messages,
    plan_alerts,
    record_monitor,
    record_presence,
    reply_for,
    report_facts,
    runtime_observation,
)

DUBAI = ZoneInfo("Asia/Dubai")
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
HANG_CONFIRM_SECONDS = 5 * 60
HANG_GRACE_SECONDS = 5 * 60
HANG_LIMIT = 3
HANG_PAUSE_SECONDS = 30 * 60
HUNG_CONDITIONS = {"no_quotes", "not_writing", "behind"}
SERVICES = (
    ("paper-vah", ("research.paper_vah", '"vah"'), ("paper", "run", "--strategy", "vah", "--detach")),
    ("paper-squeeze", ("research.paper_vah", '"squeeze"'), ("paper", "run", "--strategy", "squeeze", "--detach")),
    ("paper-levels", ("research.paper_levels",), ("paper", "run", "--strategy", "levels", "--detach")),
    ("tape", ("research.tape_recorder",), ("tape", "--detach")),
    ("book", ("research.book_recorder",), ("book", "--detach")),
    ("forward", ("research.forward_recorder",), ("forward", "--detach")),
    ("marks", ("research.mark_quotes",), ("marks", "--detach")),
)


def service_missing(commands: list[str], needles: tuple[str, ...]) -> bool:
    return not any(all(part in command for part in needles) for command in commands)


def running_commands() -> list[str]:
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    commands = []
    for container_id in ids:
        raw = subprocess.check_output(["docker", "inspect", "-f", "{{json .Config.Cmd}}", container_id], text=True)
        commands.append(raw.strip())
    return commands


def telegram_credentials(research: Path) -> tuple[str, str] | None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    path = research / "telegram.env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "TELEGRAM_BOT_TOKEN" and not token:
                token = value.strip()
            if key.strip() == "TELEGRAM_CHAT_ID" and not chat:
                chat = value.strip()
    if token and chat:
        return token, chat
    return None


def telegram_chats(research: Path) -> tuple[str, list[str]] | None:
    """Token and every allowed chat. Values are not logged."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    raw = [os.environ.get("TELEGRAM_CHAT_ID", ""), os.environ.get("TELEGRAM_CHAT_IDS", "")]
    path = research / "telegram.env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "TELEGRAM_BOT_TOKEN" and not token:
                token = value.strip()
            if key.strip() in ("TELEGRAM_CHAT_ID", "TELEGRAM_CHAT_IDS"):
                raw.append(value)
    chats = []
    for piece in raw:
        for item in str(piece).replace(";", ",").split(","):
            item = item.strip()
            if item and item not in chats:
                chats.append(item)
    if token and chats:
        return token, chats
    return None


def broadcast(token: str, chats: list[str], text: str, opener=None, html_mode: bool = False) -> bool:
    if not chats:
        return False
    return all(send_telegram(token, chat, text, opener=opener, html_mode=html_mode) for chat in chats)


def send_telegram(token: str, chat: str, text: str, opener=None, html_mode: bool = False) -> bool:
    payload = {"chat_id": chat, "text": text[:3900]}
    if html_mode:
        payload["parse_mode"] = "HTML"
        payload["disable_web_page_preview"] = True
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        TELEGRAM_URL.format(token=token),
        data=body,
        headers={"Content-Type": "application/json"},
    )
    opener = opener or urllib.request.urlopen
    try:
        with opener(request, timeout=20) as response:
            payload = json.loads(response.read().decode() or "{}")
    except (OSError, urllib.error.URLError, json.JSONDecodeError, UnicodeError):
        print("telegram send failed", flush=True)
        return False
    if not payload.get("ok"):
        print("telegram send failed", flush=True)
        return False
    return True


def acquire_keeper(path: Path):
    """Exclusive lock. A second start, even in the same moment, gets nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def record_alert(research: Path, kind: str, text: str, html: bool = False) -> None:
    path = research / "forward" / "alerts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 4096))
                blob = handle.read().decode("utf-8", "replace")
            lines = [line for line in blob.splitlines() if line.strip()]
            last = json.loads(lines[-1]) if lines else {}
        except (OSError, json.JSONDecodeError, IndexError):
            last = {}
        if last.get("kind") == kind and last.get("text") == text:
            return
    row = {"t": int(time.time()), "kind": kind, "text": text, "html": bool(html)}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def disk_alert_text(forecast: dict | None) -> str | None:
    if not forecast:
        return None
    if forecast["days_remaining"] < 30 or forecast["free_gb"] < 50:
        return f"Диск: свободно {forecast['free_gb']:.0f} ГБ, прогноз {forecast['days_remaining']:.0f} суток."
    return None


def _notify(research: Path) -> dict:
    path = research / "forward" / "notify.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_notify(research: Path, payload: dict) -> None:
    path = research / "forward" / "notify.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def directory_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for folder, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                continue
    return total


def sample_disk(research: Path) -> None:
    path = research / "forward" / "disk_samples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    if path.exists():
        last = path.read_text(encoding="utf-8").splitlines()
        if last:
            try:
                if now - int(json.loads(last[-1])["t"]) < 3600:
                    return
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
    used = sum(directory_bytes(research / name) for name in ("forward", "tape", "book", "archive"))
    row = {
        "t": now,
        "bytes": used,
        "free": shutil.disk_usage(research).free,
        "poly_bytes": directory_bytes(POLY_ROOT / "data"),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


RESTART_LIMIT = 3
PAUSE_SECONDS = 1800


def restart_alert(name: str) -> str:
    if name == "forward":
        return (
            "Прямой коллектор Bybit три раза подряд завершился сразу после запуска. "
            "Сторож не перезапускает его 30 минут. Новые сделки, ликвидации, ticker и стакан не пишутся."
        )
    return (
        f"Служба {name} три раза подряд не осталась запущенной. "
        "Сторож не перезапускает её 30 минут."
    )


def restart_plan(state: dict, missing: bool, now: int, *,
                 limit: int = RESTART_LIMIT, pause: int = PAUSE_SECONDS) -> tuple[str, dict, bool]:
    """Start a missing service, then pause after repeated failures.

    A service that is present resets the count and is not started.
    """
    consecutive = int(state.get("consecutive") or 0)
    pause_until = int(state.get("pause_until") or 0)
    if not missing:
        return "skip", {"consecutive": 0, "pause_until": 0}, False
    if pause_until and now < pause_until:
        return "skip", {"consecutive": consecutive, "pause_until": pause_until}, False
    consecutive += 1
    warn = False
    next_pause = 0
    if consecutive >= limit:
        next_pause = now + pause
        consecutive = 0
        warn = True
    return "start", {"consecutive": consecutive, "pause_until": next_pause}, warn


def quote_condition(row: dict | None, now: float) -> str:
    """What the newest sealed second says about the forward collector.

    receiving: a bid and ask were sealed in the last 15 seconds.
    behind: a quote is present, but the sealed second is late.
    no_quotes: seconds are still being sealed, without a bid and ask.
    not_writing: the newest second is older than two minutes.
    no_sample: the state file could not be read. That is not treated as a hang.
    """
    if not isinstance(row, dict) or row.get("t") is None:
        return "no_sample"
    try:
        age = float(now) - float(row["t"])
    except (TypeError, ValueError):
        return "no_sample"
    has_quote = row.get("bid") is not None and row.get("ask") is not None
    if age > 120:
        return "not_writing"
    if not has_quote:
        return "no_quotes"
    if age > 15:
        return "behind"
    return "receiving"


def hang_plan(state: dict, condition: str, now: int) -> tuple[str, dict, str | None]:
    """Restart a live collector only after a confirmed hang, then back off.

    A fresh quote clears the timer. A missing sample does not. Three restarts
    are followed by 30 minutes without another one. The grace after a restart
    covers the trade-id index load, so startup is not counted as a new hang.
    """
    since = state.get("since")
    consecutive = int(state.get("consecutive") or 0)
    pause_until = int(state.get("pause_until") or 0)
    grace_until = int(state.get("grace_until") or 0)
    recovering = bool(state.get("recovering"))
    if condition == "receiving":
        notice = "recovered" if recovering else None
        cleared = {"since": None, "consecutive": 0, "pause_until": 0, "grace_until": 0, "recovering": False}
        return "skip", cleared, notice
    if condition not in HUNG_CONDITIONS:
        return "skip", dict(state), None
    if grace_until and now < grace_until:
        return "skip", dict(state), None
    if since is None:
        since = now
    held = {
        "since": since,
        "consecutive": consecutive,
        "pause_until": pause_until,
        "grace_until": grace_until,
        "recovering": recovering,
    }
    if now - int(since) < HANG_CONFIRM_SECONDS:
        return "wait", held, None
    if pause_until and now < pause_until:
        return "skip", held, None
    consecutive += 1
    notice = "start"
    pause_out = 0
    if consecutive >= HANG_LIMIT:
        pause_out = now + HANG_PAUSE_SECONDS
        consecutive = 0
        notice = "exhausted"
    updated = {
        "since": now,
        "consecutive": consecutive,
        "pause_until": pause_out,
        "grace_until": now + HANG_GRACE_SECONDS,
        "recovering": True,
    }
    return "restart", updated, notice


def last_sealed_quote(path: Path) -> dict | None:
    """The BTC row of the newest gzip member. Missing files stay missing."""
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


def _forward_state_path(research: Path, now: float) -> Path:
    day = datetime.fromtimestamp(now, ZoneInfo("UTC")).strftime("%Y-%m-%d")
    return research / "forward" / "state" / f"{day}.jsonl.gz"


def restart_forward_container() -> bool:
    """Restart the one forward container. Other containers are not touched."""
    try:
        ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    except (OSError, subprocess.CalledProcessError):
        return False
    for container_id in ids:
        try:
            raw = subprocess.check_output(["docker", "inspect", "-f", "{{json .Config.Cmd}}", container_id], text=True)
        except (OSError, subprocess.CalledProcessError):
            continue
        if "research.forward_recorder" not in raw:
            continue
        return subprocess.call(["docker", "restart", container_id]) == 0
    return False


def recover_forward(research: Path, state: dict, now: int) -> None:
    """Restart a forward process that is up but not sealing a live quote."""
    try:
        commands = running_commands()
    except (OSError, subprocess.CalledProcessError):
        return
    if service_missing(commands, ("research.forward_recorder",)):
        return
    row = last_sealed_quote(_forward_state_path(research, now))
    condition = quote_condition(row, now)
    action, nxt, notice = hang_plan(state.get("forward_hang") or {}, condition, now)
    state["forward_hang"] = nxt
    if notice == "recovered":
        record_alert(research, "forward_recover", "Коллектор Bybit снова пишет свежую котировку.")
        return
    if action != "restart":
        return
    state["forward_recoveries"] = int(state.get("forward_recoveries") or 0) + 1
    reason = {
        "no_quotes": "процесс есть и закрывает секунды, но bid и ask пустые",
        "not_writing": "процесс есть, но секунда давно не закрывается",
        "behind": "процесс обрабатывает устаревшую очередь",
    }.get(condition, condition)
    attempt = int(nxt.get("consecutive") or 0)
    if notice == "exhausted":
        text = (
            f"Восстановление коллектора Bybit остановлено после {HANG_LIMIT} попыток. {reason}. "
            "Следующая попытка не раньше чем через 30 минут."
        )
    else:
        text = (
            f"Коллектор Bybit завис. {reason}. "
            f"Начинаю восстановление, попытка {attempt} из {HANG_LIMIT}."
        )
    record_alert(research, "forward_recover", text)
    if not restart_forward_container():
        record_alert(research, "forward_recover", "Коллектор Bybit не перезапустился: контейнер не найден.")


def _restart_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def ensure_services(root: Path, now: int | None = None) -> list[str]:
    research = root / "user_data" / "research"
    state_path = research / "forward" / "restart_state.json"
    state = _restart_state(state_path)
    commands = running_commands()
    started = []
    moment = int(time.time()) if now is None else now
    for name, needles, argv in SERVICES:
        missing = service_missing(commands, needles)
        action, nxt, warn = restart_plan(state.get(name) or {}, missing, moment)
        state[name] = nxt
        if warn:
            text = restart_alert(name)
            record_alert(research, f"{name}_restart", text)
            print(text, flush=True)
        if action != "start":
            continue
        print(f"starting {name}", flush=True)
        subprocess.call([os.environ.get("PYTHON", "python3"), str(root / "scripts" / "futures.py"), *argv], cwd=root)
        started.append(name)
    recover_forward(research, state, moment)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")
    return started


def archive_once(root: Path, research: Path) -> None:
    stamp = research / "forward" / "archive.stamp"
    today = datetime.now(DUBAI).astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%d")
    if stamp.exists() and stamp.read_text(encoding="utf-8").strip() == today:
        return
    code = subprocess.call([
        "docker", "compose", "run", "--rm", "-T", "--no-deps", "--entrypoint", "python3",
        "freqtrade", "-m", "research.forward_archive", "--root", "/freqtrade/user_data/research",
    ], cwd=root)
    if code == 0:
        stamp.write_text(today + "\n", encoding="utf-8")


def collector_presence() -> dict | None:
    try:
        commands = running_commands()
        names = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).split()
    except (OSError, subprocess.CalledProcessError):
        return None
    found = {}
    for name, needles, _argv in SERVICES:
        found[name] = {"up": not service_missing(commands, needles), "age_s": None}
    found["poly-iter10"] = {"up": any("max-poly-iter10" in name for name in names), "age_s": None}
    found["poly-iter5"] = {"up": any("max-poly-iter5" in name for name in names), "age_s": None}
    return found


def _fill_ages(collectors: dict | None, research: Path, now: float) -> dict | None:
    if collectors is None:
        return None
    status = {}
    status_path = research / "forward" / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = {}
    if status.get("asof") is not None and "forward" in collectors:
        collectors["forward"]["age_s"] = max(0.0, now - float(status["asof"]))
    poly = POLY_ROOT / "data" / "iter10" / "status.json"
    if poly.exists():
        try:
            payload = json.loads(poly.read_text(encoding="utf-8"))
            if payload.get("last_book_receive") is not None and "poly-iter10" in collectors:
                collectors["poly-iter10"]["age_s"] = max(0.0, now - float(payload["last_book_receive"]))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    scanner = POLY_ROOT / "data" / "iter5" / "live" / "status.json"
    if scanner.exists():
        try:
            payload = json.loads(scanner.read_text(encoding="utf-8"))
            if payload.get("asof_unix") is not None and "poly-iter5" in collectors:
                collectors["poly-iter5"]["age_s"] = max(0.0, now - float(payload["asof_unix"]))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return collectors


def poll_updates(token: str, offset, opener=None):
    base = TELEGRAM_URL.format(token=token).rsplit("/", 1)[0]
    url = base + "/getUpdates?timeout=0"
    if offset:
        url += "&offset=" + str(int(offset))
    request = urllib.request.Request(url)
    opener = opener or urllib.request.urlopen
    try:
        with opener(request, timeout=20) as response:
            payload = json.loads(response.read().decode())
    except (OSError, urllib.error.URLError, json.JSONDecodeError, UnicodeError):
        return [], offset
    if not isinstance(payload, dict) or not payload.get("ok"):
        return [], offset
    updates = payload.get("result") or []
    next_offset = offset
    for item in updates:
        update_id = item.get("update_id")
        if update_id is not None:
            next_offset = int(update_id) + 1
    return updates, next_offset


def notify(research: Path, collectors: dict | None = None, opener=None, now: datetime | None = None) -> None:
    credentials = telegram_chats(research)
    state = _notify(research)
    moment = now or datetime.now(DUBAI)
    dubai = moment.strftime("%Y-%m-%d")
    unix = moment.timestamp()
    if collectors is None and os.environ.get("TELEGRAM_SKIP_DOCKER") != "1":
        collectors = collector_presence()
    collectors = _fill_ages(collectors, research, unix)
    observation = runtime_observation(research, unix, collectors)
    record_presence(research, unix, collectors)
    for item in plan_alerts(state, observation):
        record_alert(research, item["kind"], item["text"], html=bool(item.get("html")))
    ready_path = research / "forward" / "ready.jsonl"
    sent = set(state.get("ready") or [])
    if ready_path.exists():
        for line in ready_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            name = item["hypothesis"]
            if name in sent or credentials is None:
                continue
            message = (
                f"Гипотеза {name} прошла порог числа и календарный срок: "
                f"{item.get('buckets')} вёдер по 5 минут и срок {ready_days(name)} суток. "
                "Окно качества данных ещё не закрыто и оценку не открывает. "
                "Если окно 24 декабря 2026, 14:38 Asia/Dubai, не пройдено, оценка не откроется сама. "
                "Число вёдер — порог накопления, не доказанная независимость и не разрешает оценку. "
                "Доходность не считалась."
            )
            if broadcast(*credentials, message, opener=opener):
                sent.add(name)
    state["ready"] = sorted(sent)
    samples = []
    sample_path = research / "forward" / "disk_samples.jsonl"
    if sample_path.exists():
        samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    forecast = disk_forecast(samples[-48:])
    warning = disk_alert_text(forecast)
    if warning and state.get("disk_noted") != dubai:
        record_alert(research, "disk", warning)
        state["disk_noted"] = dubai
    sent_alerts = set(state.get("alerts") or [])
    alert_path = research / "forward" / "alerts.jsonl"
    if credentials and alert_path.exists():
        for line in alert_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = f"{item.get('t')}:{item.get('kind')}"
            if key in sent_alerts:
                continue
            if broadcast(*credentials, str(item.get("text") or ""), opener=opener, html_mode=bool(item.get("html"))):
                sent_alerts.add(key)
    state["alerts"] = sorted(sent_alerts)
    if credentials and state.get("daily") != dubai and moment.hour == 15:
        facts = report_facts(research, unix, collectors)
        if facts.get("paper") is None:
            if state.get("daily_missing") != dubai:
                broadcast(*credentials, "Снимок лаборатории недоступен.", opener=opener, html_mode=True)
                state["daily_missing"] = dubai
        elif all(broadcast(*credentials, part, opener=opener, html_mode=True) for part in daily_messages(facts)):
            state["daily"] = dubai
    if credentials:
        updates, offset = poll_updates(credentials[0], state.get("update_offset"), opener=opener)
        state["update_offset"] = offset
        facts = None
        for update in updates:
            message = update.get("message") or update.get("edited_message") or {}
            chat = (message.get("chat") or {}).get("id")
            text = message.get("text")
            if chat is None or not chat_allowed(chat, credentials[1]):
                continue
            if facts is None:
                facts = report_facts(research, unix, collectors)
            for part in reply_for(chat, credentials[1], text, facts) or []:
                broadcast(credentials[0], [str(chat)], part, opener=opener, html_mode=True)
    state["telegram"] = "configured" if credentials else "not_configured"
    _save_notify(research, state)


def send_report_now(root: Path) -> int:
    """One compact report to the allowed chats. No orders and no lock."""
    research = root / "user_data" / "research"
    credentials = telegram_chats(research)
    if credentials is None:
        print("telegram not configured")
        return 1
    moment = time.time()
    collectors = _fill_ages(collector_presence(), research, moment)
    facts = report_facts(research, moment, collectors)
    parts = daily_messages(facts)
    if not parts:
        print("telegram send failed")
        return 1
    ok = all(broadcast(*credentials, part, html_mode=True) for part in parts)
    print(("delivered" if ok else "telegram send failed"), len(parts))
    return 0 if ok else 1


def once(root: Path) -> None:
    research = root / "user_data" / "research"
    ensure_services(root)
    sample_disk(research)
    archive_once(root, research)
    register_window(research)
    write_if_due(research, int(time.time()))
    write_prospective_if_due(research, int(time.time()))
    write_census_if_due(research, time.time())
    write(research, daily=False)
    record_monitor(research, time.time())
    notify(research)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keep the lab running. No scoring and no orders.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    research = args.root / "user_data" / "research"
    lock = acquire_keeper(research / "forward" / "keeper.pid")
    if lock is None:
        print("keeper already running")
        return 0
    if args.once:
        once(args.root)
        return 0
    while True:
        try:
            once(args.root)
        except Exception as error:
            text = f"Сторож остановил цикл: {error!r}"
            print(text, flush=True)
            try:
                record_alert(research, "keeper", text)
            except OSError:
                pass
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
