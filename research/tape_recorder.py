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


def compact(message: dict) -> list[dict]:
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
                    message = json.loads(raw)
                    if message.get("success") is False or message.get("op") == "subscribe":
                        print(message, flush=True)
                    rows = compact(message)
                    if not rows:
                        continue
                    path = out / f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
                    with path.open("a", encoding="utf-8") as handle:
                        for row in rows:
                            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception as error:
            print(f"{datetime.now(UTC).isoformat()} reconnect {error!r}", flush=True)
            await asyncio.sleep(5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public trade and liquidation recorder, read-only.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    args = parser.parse_args(argv)
    asyncio.run(_listen(args.symbols, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
