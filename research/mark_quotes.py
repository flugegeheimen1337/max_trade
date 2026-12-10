"""Read-only best bid and ask for open paper symbols.

This process does not write the forward sample, does not emit signals, and
does not send orders. A repeated orderbook.1 snapshot with the same update id
refreshes the quote time. It is not stored as a trade.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from research.forward_rules import level1_update

URL = "wss://stream.bybit.com/v5/public/linear"


def open_symbols(root: Path) -> list[str]:
    symbols = set()
    paper = root / "paper"
    if not paper.exists():
        return []
    for path in paper.glob("*/state.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for trade in state.get("open") or []:
            symbol = trade.get("symbol")
            if symbol:
                symbols.add(str(symbol))
    return sorted(symbols)


def apply_mark(book: dict, message: dict, received: float) -> str:
    data = message.get("data") or {}
    if isinstance(data, list):
        data = data[0] if data else {}
    symbol = str(data.get("s") or "")
    if not symbol:
        return "ignore"
    decision = level1_update(book.get("u"), data.get("u"))
    if decision == "ignore":
        return "ignore"
    if decision == "same":
        book["same_update"] = int(book.get("same_update") or 0) + 1
    bids = data.get("b") or []
    asks = data.get("a") or []
    if bids and asks:
        bid = float(bids[0][0])
        ask = float(asks[0][0])
        if bid > 0 and ask > bid:
            book["bid"] = bid
            book["ask"] = ask
            book["bid_size"] = float(bids[0][1])
            book["ask_size"] = float(asks[0][1])
            book["received_ms"] = int(received * 1000)
            book["exchange_ts"] = message.get("ts")
    if data.get("u") is not None:
        book["u"] = int(data["u"])
    book["symbol"] = symbol
    return decision


def write_marks(path: Path, books: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "asof": int(time.time()),
        "symbols": {
            symbol: {
                "bid": book.get("bid"),
                "ask": book.get("ask"),
                "received_ms": book.get("received_ms"),
                "exchange_ts": book.get("exchange_ts"),
                "u": book.get("u"),
                "same_update": int(book.get("same_update") or 0),
            }
            for symbol, book in sorted(books.items())
        },
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


async def run(root: Path) -> None:
    import websockets

    books: dict[str, dict] = {}
    out = root / "forward" / "marks.json"
    while True:
        symbols = open_symbols(root)
        if not symbols:
            await asyncio.sleep(30)
            continue
        topics = [f"orderbook.1.{symbol}" for symbol in symbols]
        try:
            async with websockets.connect(URL, ping_interval=20, max_size=2_000_000) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": topics}))
                subscribed = set(symbols)
                last_write = 0.0
                last_refresh = time.time()
                async for raw in ws:
                    received = time.time()
                    if received - last_refresh >= 60:
                        current = set(open_symbols(root))
                        last_refresh = received
                        if current != subscribed:
                            break
                    message = json.loads(raw)
                    if message.get("op") in ("subscribe", "ping", "pong"):
                        continue
                    data = message.get("data") or {}
                    if isinstance(data, list):
                        data = data[0] if data else {}
                    symbol = str(data.get("s") or "")
                    if symbol not in subscribed:
                        continue
                    apply_mark(books.setdefault(symbol, {}), message, received)
                    if received - last_write >= 1:
                        write_marks(out, books)
                        last_write = received
        except Exception as error:
            print(f"mark quotes reconnect {error!r}", flush=True)
            await asyncio.sleep(5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only quotes for open paper symbols. No orders.")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    asyncio.run(run(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
