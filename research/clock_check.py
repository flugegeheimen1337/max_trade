"""Host clock against chrony. The offset is reported, not stepped."""

from __future__ import annotations

import subprocess


def parse_tracking(text: str) -> dict:
    fields = {}
    for line in text.splitlines():
        name, _, raw = line.partition(":")
        fields[name.strip()] = raw.strip()
    system = fields.get("System time", "")
    fast = None
    if "seconds" in system:
        try:
            fast = float(system.split()[0])
        except ValueError:
            fast = None
        if "slow" in system and fast is not None:
            fast = -fast
    def seconds(label: str):
        raw = fields.get(label, "")
        if "seconds" not in raw:
            return None
        try:
            return float(raw.split()[0])
        except ValueError:
            return None
    return {
        "available": fast is not None,
        "system_fast_ms": None if fast is None else round(fast * 1000, 3),
        "last_offset_ms": None if seconds("Last offset") is None else round(seconds("Last offset") * 1000, 3),
        "rms_offset_ms": None if seconds("RMS offset") is None else round(seconds("RMS offset") * 1000, 3),
        "root_delay_ms": None if seconds("Root delay") is None else round(seconds("Root delay") * 1000, 3),
        "leap": fields.get("Leap status"),
    }


def read_clock() -> dict:
    try:
        completed = subprocess.run(["chronyc", "tracking"], check=False, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False}
    if completed.returncode != 0:
        return {"available": False}
    return parse_tracking(completed.stdout)
