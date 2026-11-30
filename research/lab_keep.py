"""Keep the paper books and collectors running, and send the daily note.

One process. It starts a service only when that service is absent, so a restart
does not create a second copy. It does not score the eight hypotheses.
"""

from __future__ import annotations

import argparse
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

DUBAI = ZoneInfo("Asia/Dubai")
SERVICES = (
    ("paper-vah", ("research.paper_vah", '"vah"'), ("paper", "run", "--strategy", "vah", "--detach")),
    ("paper-squeeze", ("research.paper_vah", '"squeeze"'), ("paper", "run", "--strategy", "squeeze", "--detach")),
    ("paper-levels", ("research.paper_levels",), ("paper", "run", "--strategy", "levels", "--detach")),
    ("tape", ("research.tape_recorder",), ("tape", "--detach")),
    ("book", ("research.book_recorder",), ("book", "--detach")),
    ("forward", ("research.forward_recorder",), ("forward", "--detach")),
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


def send_telegram(token: str, chat: str, text: str) -> bool:
    body = json.dumps({"chat_id": chat, "text": text[:4000]}).encode()
    request = urllib.request.Request(
        "https://api.telegram.org/bot" + token + "/sendMessage",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            response.read()
        return True
    except (OSError, urllib.error.URLError):
        print("telegram send failed", flush=True)
        return False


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


def ensure_services(root: Path) -> list[str]:
    commands = running_commands()
    started = []
    for name, needles, argv in SERVICES:
        if not service_missing(commands, needles):
            continue
        print(f"starting {name}", flush=True)
        subprocess.call([os.environ.get("PYTHON", "python3"), str(root / "scripts" / "futures.py"), *argv], cwd=root)
        started.append(name)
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
            if name in sent:
                continue
            message = (f"Гипотеза {name} достигла критерия готовности: "
                       f"{item.get('buckets')} независимых 5-минутных вёдер. Доходность не считалась.")
            if credentials is None:
                sent.add(name)
            elif send_telegram(*credentials, message):
                sent.add(name)
    state["ready"] = sorted(sent)
    samples = []
    sample_path = research / "forward" / "disk_samples.jsonl"
    if sample_path.exists():
        samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    forecast = disk_forecast(samples[-48:])
    if (credentials and forecast and state.get("disk") != dubai
            and (forecast["days_remaining"] < 30 or forecast["free_gb"] < 50)):
        if send_telegram(*credentials, f"Диск: свободно {forecast['free_gb']:.0f} ГБ, прогноз {forecast['days_remaining']:.0f} суток."):
            state["disk"] = dubai
    state["telegram"] = "configured" if credentials else "not_configured"
    _save_notify(research, state)


def once(root: Path) -> None:
    research = root / "user_data" / "research"
    ensure_services(root)
    sample_disk(research)
    archive_once(root, research)
    write(research, daily=False)
    notify(research)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keep the lab running. No scoring and no orders.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    research = args.root / "user_data" / "research"
    pid_path = research / "forward" / "keeper.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    if pid_path.exists():
        try:
            old = int(pid_path.read_text(encoding="utf-8").strip())
            os.kill(old, 0)
        except (OSError, ValueError):
            old = None
        else:
            if old != os.getpid():
                print("keeper already running")
                return 0
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    if args.once:
        once(args.root)
        return 0
    while True:
        try:
            once(args.root)
        except Exception as error:
            print(f"keeper error {error!r}", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
