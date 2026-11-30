"""Records the public Bybit order book (1000 levels, about ±0.5%) once a minute.

Bybit's historical order book files keep only 200 levels (about ±0.05% on BTC),
so liquidity walls further from the price have to be collected going forward.
Per snapshot and symbol it stores the mid price, resting size in 0.05% buckets
out to ±0.5%, and the five largest levels on each side. No keys, read-only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from research.bybit_history import _call, _exchange

BUCKET = 0.0005
BUCKETS = 10
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "SUIUSDT",
                   "LINKUSDT", "AVAXUSDT")


def summarise(book: dict) -> dict:
    bids = [(float(p), float(q)) for p, q in book["b"]]
    asks = [(float(p), float(q)) for p, q in book["a"]]
    mid = (bids[0][0] + asks[0][0]) / 2
    bid_buckets, ask_buckets = [0.0] * BUCKETS, [0.0] * BUCKETS
    for price, size in bids:
        k = int((1 - price / mid) / BUCKET)
        if k < BUCKETS:
            bid_buckets[k] += size * price
    for price, size in asks:
        k = int((price / mid - 1) / BUCKET)
        if k < BUCKETS:
            ask_buckets[k] += size * price
    return {
        "mid": mid,
        "spread_bps": (asks[0][0] - bids[0][0]) / mid * 10_000,
        "bid_usd": [round(v) for v in bid_buckets], "ask_usd": [round(v) for v in ask_buckets],
        "bid_walls": sorted(bids, key=lambda x: -x[1])[:5], "ask_walls": sorted(asks, key=lambda x: -x[1])[:5],
        "range": [bids[-1][0], asks[-1][0]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minute order book recorder, read-only.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--every", type=float, default=60.0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    exchange = _exchange()
    while True:
        started = time.time()
        now = datetime.now(UTC)
        path = args.out / f"{now:%Y-%m-%d}.jsonl.gz"
        lines = []
        for symbol in args.symbols:
            try:
                result = _call(exchange.publicGetV5MarketOrderbook,
                               {"category": "linear", "symbol": symbol, "limit": 1000})["result"]
                lines.append(json.dumps({"ts": int(result["ts"]), "s": symbol, **summarise(result)}))
            except Exception as error:  # keep recording the other symbols
                print(f"{now.isoformat()} {symbol} error: {error!r}", flush=True)
        with gzip.open(path, "at", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        time.sleep(max(1.0, args.every - (time.time() - started)))


if __name__ == "__main__":
    raise SystemExit(main())
