"""Keep the paper books and collectors running, and send the daily note.

One process. It starts a service only when that service is absent, so a restart
does not create a second copy. It does not score the eight hypotheses.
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
from research.quality_horizon import register_window, write_if_due

DUBAI = ZoneInfo("Asia/Dubai")
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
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


def send_telegram(token: str, chat: str, text: str, opener=None) -> bool:
    body = json.dumps({"chat_id": chat, "text": text[:4000]}).encode()
    request = urllib.request.Request(
        TELEGRAM_URL.format(token=token),
        data=body,
        headers={"Content-Type": "application/json"},
    )
    opener = opener or urllib.request.urlopen
    try:
        with opener(request, timeout=20) as response:
            response.read()
        return True
    except (OSError, urllib.error.URLError):
        print("telegram send failed", flush=True)
        return False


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


def record_alert(research: Path, kind: str, text: str) -> None:
    path = research / "forward" / "alerts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines:
            try:
                last = json.loads(lines[-1])
            except json.JSONDecodeError:
                last = {}
            if last.get("kind") == kind and last.get("text") == text:
                return
    row = {"t": int(time.time()), "kind": kind, "text": text}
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
    row = {"t": now, "bytes": used, "free": shutil.disk_usage(research).free}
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


def notify(research: Path) -> None:
    credentials = telegram_credentials(research)
    state = _notify(research)
    dubai = datetime.now(DUBAI).strftime("%Y-%m-%d")
    report_path = research / "forward" / "reports" / "latest.md"
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if credentials and state.get("daily") != dubai and datetime.now(DUBAI).hour == 0 and datetime.now(DUBAI).minute >= 5:
        if send_telegram(*credentials, text or "Снимок лаборатории пуст."):
            state["daily"] = dubai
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
            message = (f"Гипотеза {name} достигла критерия готовности: "
                       f"{item.get('buckets')} независимых 5-минутных вёдер. Доходность не считалась. "
                       "Число вёдер не разрешает оценку: сначала сверка качества данных с протоколом. "
                       "Отдельное 14-суточное окно качества идёт с запуска iteration-24.2.")
            if send_telegram(*credentials, message):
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
            if send_telegram(*credentials, str(item.get("text") or "")):
                sent_alerts.add(key)
    state["alerts"] = sorted(sent_alerts)
    state["telegram"] = "configured" if credentials else "not_configured"
    _save_notify(research, state)


def once(root: Path) -> None:
    research = root / "user_data" / "research"
    ensure_services(root)
    sample_disk(research)
    archive_once(root, research)
    register_window(research)
    write_if_due(research, int(time.time()))
    write(research, daily=False)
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
