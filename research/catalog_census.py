"""Hourly count of Polymarket expiries. It does not subscribe or start MS-300-v2.

A shared expiry is one event across coins and strikes. Markets are not ranked
by price or by a previous result.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

POLY_ROOT = Path("/home/flugegeheimen/max_poly_lab")
COMPACT = POLY_ROOT / "data" / "iter4" / "compact.jsonl"
REWARD = POLY_ROOT / "data" / "iter10" / "reward_assets.json"
HORIZON_S = 14 * 86400
MIN_REMAINING_S = 300


def _unix(value) -> int | None:
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str) or not value:
        return None
    text = value.replace("Z", "+00:00")
    try:
        return int(datetime.fromisoformat(text).timestamp())
    except ValueError:
        return None


def _reward_ids() -> set[str]:
    try:
        payload = json.loads(REWARD.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    rows = payload if isinstance(payload, list) else []
    return {str(row.get("market_id") or "") for row in rows if isinstance(row, dict)}


def census(now: float) -> dict:
    """Open markets whose end is inside the next 14 days, grouped by expiry."""
    reward = _reward_ids()
    ends: dict[int, int] = {}
    clusters: set[tuple[str, int]] = set()
    markets = 0
    beyond_ends: set[int] = set()
    now_i = int(now)
    if COMPACT.exists():
        for line in COMPACT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            market_id = str(row.get("market_id") or row.get("id") or "")
            if market_id in reward:
                continue
            if str(row.get("status") or "") != "accepting" and row.get("accepting") is not True:
                continue
            instrument = str(row.get("instrument") or "")
            if not instrument or "twap-60s" in instrument:
                continue
            assets = [item for item in (row.get("assets") or []) if item]
            if assets and len(set(map(str, assets))) != 2:
                continue
            end = _unix(row.get("end") or row.get("endDate"))
            if end is None:
                continue
            remaining = end - now_i
            if remaining <= MIN_REMAINING_S:
                continue
            if remaining > HORIZON_S:
                if remaining <= HORIZON_S + 86400:
                    beyond_ends.add(end)
                continue
            markets += 1
            ends[end] = ends.get(end, 0) + 1
            clusters.add((instrument, end))
    return {
        "t": now_i,
        "markets": markets,
        "instrument_end_clusters": len(clusters),
        "unique_ends": len(ends),
        "ends": sorted(ends),
        "beyond_next_day": len(beyond_ends),
        "independence": "one shared expiry is one event",
        "profit_used": False,
        "protocol_started": False,
    }


def census_path(research: Path) -> Path:
    return research / "forward" / "quality" / "ms300-catalog-census.jsonl"


def write_census_if_due(research: Path, now: float, interval_s: int = 3600) -> dict | None:
    path = census_path(research)
    previous = None
    if path.exists():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            try:
                previous = json.loads(lines[-1])
            except json.JSONDecodeError:
                previous = None
    if previous and now - float(previous.get("t") or 0) < interval_s:
        return None
    row = census(now)
    if previous is None:
        row["new_ends"] = None
        row["ended_since_previous"] = None
    else:
        prior_ends = {int(item) for item in previous.get("ends") or []}
        current = set(row["ends"])
        row["new_ends"] = len(current - prior_ends)
        row["ended_since_previous"] = len(prior_ends - current)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row


def census_origin(research: Path) -> dict:
    """The first census row. Later hourly rows do not move the 24-hour decision."""
    path = census_path(research)
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("t") is not None:
            return row
    return {}


def latest_census(research: Path) -> dict:
    path = census_path(research)
    if not path.exists():
        return {}
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            last = json.loads(line)
        except json.JSONDecodeError:
            continue
    return last or {}
