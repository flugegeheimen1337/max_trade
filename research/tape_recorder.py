"""Records public Bybit trades and liquidation prints going forward.

Historical candles have no taker side, and the liquidation REST endpoints answer
404, so neither CVD nor liquidation history can be backtested from stored files.
This process only listens. No keys, no orders.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

URL = "wss://stream.bybit.com/v5/public/linear"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "SUIUSDT",
                   "LINKUSDT", "AVAXUSDT")


def topics(symbols: list[str]) -> list[str]:
    names = []
    for symbol in symbols:
        names.append(f"publicTrade.{symbol}")
        names.append(f"allLiquidation.{symbol}")
    return names


def compact(message: dict, received_ms: int | None = None) -> list[dict]:
    topic = str(message.get("topic") or "")
    kind = "trade" if topic.startswith("publicTrade.") else "liquidation" if topic.startswith("allLiquidation.") else ""
    if not kind:
        return []
    rows = []
    for item in message.get("data") or []:
        if not isinstance(item, dict):
            continue
        rows.append({
            "kind": kind,
            "symbol": item.get("s") or topic.split(".", 1)[-1],
            "side": item.get("S"),
            "size": item.get("v"),
            "price": item.get("p"),
            "time": item.get("T"),
            "id": item.get("i"),
            "received": received_ms,
        })
    return rows


async def _listen(symbols: list[str], out: Path) -> None:
    import websockets

    out.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            async with websockets.connect(URL, ping_interval=20) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": topics(symbols)}))
                print(f"{datetime.now(UTC).isoformat()} subscribed {len(symbols)} symbols", flush=True)
                async for raw in ws:
                    received_ms = int(datetime.now(UTC).timestamp() * 1000)
                    message = json.loads(raw)
                    if message.get("success") is False or message.get("op") == "subscribe":
                        print(message, flush=True)
                    rows = compact(message, received_ms)
                    if not rows:
                        continue
                    path = out / f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
                    with path.open("a", encoding="utf-8") as handle:
                        for row in rows:
                            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception as error:
            print(f"{datetime.now(UTC).isoformat()} reconnect {error!r}", flush=True)
            await asyncio.sleep(5)


def audit(directory: Path) -> dict:
    """Count the tape. A missing trade id is a gap only after ids start; older rows have none."""
    files = sorted(directory.glob("*.jsonl"))
    kinds: dict[str, int] = {}
    per_symbol: dict[str, int] = {}
    seen_print: set[tuple] = set()
    seen_id: set[tuple] = set()
    dup_print = 0
    dup_id = 0
    rows = 0
    received_rows = 0
    lags: list[int] = []
    last_time: dict[tuple, int] = {}
    reversals = 0
    gaps_over_5m: dict[str, int] = {}
    max_gap_s: dict[str, float] = {}
    trade_ids: dict[str, list[int]] = {}
    non_integer_ids = 0
    liquidation = {"rows": 0, "with_id": 0, "with_received": 0, "missing": {}, "sides": {}}
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                kind = str(row.get("kind") or "")
                symbol = str(row.get("symbol") or "")
                kinds[kind] = kinds.get(kind, 0) + 1
                per_symbol[f"{kind}:{symbol}"] = per_symbol.get(f"{kind}:{symbol}", 0) + 1
                printed = (kind, symbol, row.get("time"), row.get("side"), row.get("size"), row.get("price"))
                if printed in seen_print:
                    dup_print += 1
                else:
                    seen_print.add(printed)
                if row.get("id") not in (None, ""):
                    identity = (kind, symbol, str(row["id"]))
                    if identity in seen_id:
                        dup_id += 1
                    else:
                        seen_id.add(identity)
                    if kind == "trade":
                        try:
                            trade_ids.setdefault(symbol, []).append(int(row["id"]))
                        except (TypeError, ValueError):
                            non_integer_ids += 1
                if row.get("received") is not None:
                    received_rows += 1
                    if row.get("time") is not None:
                        lags.append(int(row["received"]) - int(row["time"]))
                stamp = row.get("time")
                if stamp is not None and symbol:
                    key = (kind, symbol)
                    current = int(stamp)
                    previous = last_time.get(key)
                    if previous is not None:
                        delta = current - previous
                        if delta < 0:
                            reversals += 1
                        elif kind == "trade" and delta > 300_000:
                            gaps_over_5m[symbol] = gaps_over_5m.get(symbol, 0) + 1
                            max_gap_s[symbol] = max(max_gap_s.get(symbol, 0.0), delta / 1000)
                    last_time[key] = current
                if kind == "liquidation":
                    liquidation["rows"] += 1
                    if row.get("id") not in (None, ""):
                        liquidation["with_id"] += 1
                    if row.get("received") is not None:
                        liquidation["with_received"] += 1
                    for field in ("symbol", "side", "size", "price", "time"):
                        if row.get(field) in (None, ""):
                            liquidation["missing"][field] = liquidation["missing"].get(field, 0) + 1
                    side = str(row.get("side"))
                    liquidation["sides"][side] = liquidation["sides"].get(side, 0) + 1
    id_gaps = {}
    for symbol, values in trade_ids.items():
        ordered = sorted(set(values))
        missing = 0
        holes = 0
        for left, right in zip(ordered, ordered[1:]):
            if right > left + 1:
                holes += 1
                missing += right - left - 1
        id_gaps[symbol] = {"ids": len(ordered), "holes": holes, "missing_ids": missing}
    lags.sort()

    def _pct(q: float) -> int | None:
        if not lags:
            return None
        return int(lags[min(len(lags) - 1, int(q * (len(lags) - 1)))])

    return {
        "files": [path.name for path in files],
        "rows": rows,
        "kinds": kinds,
        "per_symbol": per_symbol,
        "duplicate_prints": dup_print,
        "duplicate_ids": dup_id,
        "rows_with_receive_time": received_rows,
        "receive_minus_event_ms": {"p50": _pct(0.50), "p95": _pct(0.95), "max": lags[-1] if lags else None},
        "time_reversals": reversals,
        "trade_gaps_over_5min": gaps_over_5m,
        "max_trade_gap_seconds": max_gap_s,
        "trade_id_holes_after_ids_started": id_gaps,
        "trade_ids_not_integers": non_integer_ids,
        "liquidation": liquidation,
        "reconnects_in_file": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public trade and liquidation recorder, read-only.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--audit", action="store_true", help="Count an existing tape and exit. Does not connect.")
    args = parser.parse_args(argv)
    if args.audit:
        print(json.dumps(audit(args.out), indent=1))
        return 0
    asyncio.run(_listen(args.symbols, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
