"""Sum of public funding rates for an open paper trade. No key and no order."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

URL = "https://api.bybit.com/v5/market/funding/history"


def funding_rate_sum(symbol: str, start_ms: int, end_ms: int, opener=None) -> float | None:
    opener = opener or urllib.request.urlopen
    total = 0.0
    seen = False
    cursor = end_ms
    for _ in range(8):
        query = urllib.parse.urlencode({
            "category": "linear",
            "symbol": symbol,
            "startTime": start_ms,
            "endTime": cursor,
            "limit": 200,
        })
        request = urllib.request.Request(f"{URL}?{query}", headers={"User-Agent": "max-trade-lab"})
        try:
            with opener(request, timeout=20) as response:
                payload = json.loads(response.read().decode())
        except (OSError, json.JSONDecodeError, TypeError):
            return None
        rows = ((payload.get("result") or {}).get("list") or []) if isinstance(payload, dict) else []
        if not rows:
            break
        for item in rows:
            stamp = int(item["fundingRateTimestamp"])
            if start_ms <= stamp <= end_ms:
                total += float(item["fundingRate"])
                seen = True
        oldest = min(int(item["fundingRateTimestamp"]) for item in rows)
        if oldest <= start_ms or len(rows) < 200:
            break
        cursor = oldest - 1
    return total if seen else 0.0
