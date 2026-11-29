"""Full Bybit USDT perpetual history from public endpoints, including closed contracts.

Freqtrade only downloads markets that are listed today, so delisted contracts
(LUNA, FTT, ...) are missing from its data. This module pages the v5 public API
directly and writes files in the freqtrade layout, so the scan and portfolio
modules read them unchanged:

    <out>/instruments.json
    <out>/daily/<SYMBOL>.feather                       daily candles with turnover
    <out>/futures/<BASE>_USDT_USDT-<tf>-futures.feather  1h, and 4h/1d resampled
    <out>/futures/<BASE>_USDT_USDT-1h-funding_rate.feather
    <out>/daily/<SYMBOL>-funding.feather               first 60 days after launch
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from research.pit_universe import build

KLINE_PAGE = 1000
FUNDING_PAGE = 200
DAY_MS = 86_400_000
HOUR_MS = 3_600_000


def pair_of(symbol: str) -> str:
    return f"{symbol.removesuffix('USDT')}/USDT:USDT"


def file_stem(symbol: str) -> str:
    return f"{symbol.removesuffix('USDT')}_USDT_USDT"


def _retryable() -> tuple[type[Exception], ...]:
    try:
        import ccxt
    except ImportError:
        return ()
    return (ccxt.RateLimitExceeded, ccxt.NetworkError)


def _call(method, params: dict, attempts: int = 6) -> dict:
    retryable = _retryable()
    for attempt in range(attempts):
        try:
            return method(params)
        except retryable:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt * 2)
    raise AssertionError("unreachable")


def _exchange():
    import ccxt

    return ccxt.bybit({"enableRateLimit": True})


def instruments(exchange) -> list[dict]:
    out = []
    for status in ("Trading", "Closed"):
        cursor = ""
        while True:
            params = {"category": "linear", "status": status, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            result = _call(exchange.publicGetV5MarketInstrumentsInfo, params)["result"]
            for item in result["list"]:
                if item["quoteCoin"] == "USDT" and item["contractType"] == "LinearPerpetual":
                    delivery = int(item.get("deliveryTime") or 0)
                    out.append({"symbol": item["symbol"], "status": status,
                                "launch_ms": int(item["launchTime"]), "delivery_ms": delivery or None})
            cursor = result.get("nextPageCursor") or ""
            if not cursor:
                break
    return out


def klines(exchange, symbol: str, interval: str, start_ms: int, end_ms: int, step_ms: int) -> pd.DataFrame:
    rows: dict[int, list] = {}
    cursor = end_ms
    while cursor >= start_ms:
        items = _call(exchange.publicGetV5MarketKline, {
            "category": "linear", "symbol": symbol, "interval": interval,
            "start": start_ms, "end": cursor, "limit": KLINE_PAGE,
        })["result"]["list"]
        if not items:
            break
        for item in items:
            rows[int(item[0])] = item
        oldest = min(int(item[0]) for item in items)
        if oldest <= start_ms or len(items) < KLINE_PAGE:
            break
        cursor = oldest - step_ms
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])
    df = pd.DataFrame([rows[k] for k in sorted(rows)],
                      columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df["date"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume", "turnover"):
        df[column] = df[column].astype(float)
    return df[["date", "open", "high", "low", "close", "volume", "turnover"]]


def funding(exchange, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: dict[int, float] = {}
    cursor = end_ms
    while cursor >= start_ms:
        items = _call(exchange.publicGetV5MarketFundingHistory, {
            "category": "linear", "symbol": symbol, "startTime": start_ms, "endTime": cursor,
            "limit": FUNDING_PAGE,
        })["result"]["list"]
        if not items:
            break
        for item in items:
            rows[int(item["fundingRateTimestamp"])] = float(item["fundingRate"])
        oldest = min(int(item["fundingRateTimestamp"]) for item in items)
        if oldest <= start_ms or len(items) < FUNDING_PAGE:
            break
        cursor = oldest - 1
    df = pd.DataFrame(sorted(rows.items()), columns=["ts", "funding_rate"])
    df["date"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    return df[["date", "funding_rate"]]


def resample(hourly: pd.DataFrame, rule: str) -> pd.DataFrame:
    grouped = hourly.set_index("date").resample(rule, label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["close"]).reset_index()


def _window(item: dict, start_ms: int, now_ms: int) -> tuple[int, int]:
    return max(start_ms, item["launch_ms"]), min(item["delivery_ms"] or now_ms, now_ms)


def cmd_instruments(out: Path) -> None:
    items = instruments(_exchange())
    (out / "instruments.json").write_text(json.dumps(items, indent=1) + "\n", encoding="utf-8")
    print(f"instruments={len(items)} closed={sum(i['status'] == 'Closed' for i in items)}")


def _load_instruments(out: Path) -> list[dict]:
    return json.loads((out / "instruments.json").read_text(encoding="utf-8"))


def cmd_daily(out: Path, start_ms: int) -> None:
    exchange = _exchange()
    now_ms = int(time.time() * 1000) // DAY_MS * DAY_MS
    folder = out / "daily"
    folder.mkdir(parents=True, exist_ok=True)
    for n, item in enumerate(_load_instruments(out), 1):
        path = folder / f"{item['symbol']}.feather"
        if path.exists():
            continue
        a, b = _window(item, start_ms, now_ms)
        klines(exchange, item["symbol"], "D", a, b, DAY_MS).reset_index(drop=True).to_feather(path)
        if n % 50 == 0:
            print(f"daily {n}", flush=True)


INTRADAY_START = "2024-01"
FIVE_MIN_MS = 300_000


def cmd_intraday(out: Path, universe: Path, shard: tuple[int, int] = (0, 1)) -> None:
    """5m candles since 2024 for every pair that was in the monthly set since then."""
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    pairs = sorted({p for m, members in months.items() if m >= INTRADAY_START for p in members})
    launch = {pair_of(i["symbol"]): i for i in _load_instruments(out)}
    start_ms = int(datetime.strptime(INTRADAY_START, "%Y-%m").replace(tzinfo=UTC).timestamp() * 1000)
    now_ms = int(time.time() * 1000) // FIVE_MIN_MS * FIVE_MIN_MS
    folder = out / "intraday"
    folder.mkdir(parents=True, exist_ok=True)
    exchange = _exchange()
    index, count = shard
    for n, pair in enumerate(pairs[index::count], 1):
        path = folder / f"{file_stem(launch[pair]['symbol'])}-5m-futures.feather"
        if path.exists():
            continue
        a, b = _window(launch[pair], start_ms, now_ms)
        klines(exchange, launch[pair]["symbol"], "5", a, b, FIVE_MIN_MS).reset_index(drop=True).to_feather(path)
        print(f"intraday {n}/{len(pairs[index::count])} {pair}", flush=True)


LISTING_FUNDING_DAYS = 60


def cmd_listing_funding(out: Path, start_ms: int, shard: tuple[int, int] = (0, 1)) -> None:
    exchange = _exchange()
    now_ms = int(time.time() * 1000)
    index, count = shard
    items = [i for i in _load_instruments(out) if i["launch_ms"] >= start_ms]
    for n, item in enumerate(items[index::count], 1):
        path = out / "daily" / f"{item['symbol']}-funding.feather"
        if path.exists():
            continue
        end = min(item["launch_ms"] + LISTING_FUNDING_DAYS * DAY_MS, item["delivery_ms"] or now_ms, now_ms)
        funding(exchange, item["symbol"], item["launch_ms"], end).to_feather(path)
        if n % 50 == 0:
            print(f"listing funding {n}/{len(items[index::count])}", flush=True)


def cmd_pit(out: Path, start: str, top: int, min_age_days: int, min_turnover: float, universe: Path) -> None:
    turnover, launch = {}, {}
    for item in _load_instruments(out):
        path = out / "daily" / f"{item['symbol']}.feather"
        if not path.exists():
            continue
        df = pd.read_feather(path)
        if df.empty:
            continue
        pair = pair_of(item["symbol"])
        series = df.set_index("date")["turnover"]
        turnover[pair] = series
        launch[pair] = max(pd.Timestamp(item["launch_ms"], unit="ms", tz="UTC"), series.index.min())
    months = list(pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(datetime.now(UTC).date(), tz="UTC"),
                                freq="MS", tz="UTC"))
    result = build(turnover, launch, months, top=top, min_age_days=min_age_days, min_turnover=min_turnover)
    payload = {
        "rule": f"top {top} by 30d turnover before the month, listed >= {min_age_days} days, "
                f"turnover >= {min_turnover:,.0f} USDT/day, active and closed Bybit USDT perpetuals",
        "caveat": "Includes contracts closed before today; a position in a closed contract exits at its last close.",
        "months": result,
    }
    universe.parent.mkdir(parents=True, exist_ok=True)
    universe.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    members = sorted({p for pairs in result.values() for p in pairs})
    print(f"months={len(result)} members={len(members)}")


def cmd_hourly(out: Path, universe: Path, start_ms: int, shard: tuple[int, int] = (0, 1)) -> None:
    exchange = _exchange()
    months = json.loads(universe.read_text(encoding="utf-8"))["months"]
    members = {p for pairs in months.values() for p in pairs}
    now_ms = int(time.time() * 1000) // HOUR_MS * HOUR_MS
    folder = out / "futures"
    folder.mkdir(parents=True, exist_ok=True)
    selected = [item for item in _load_instruments(out) if pair_of(item["symbol"]) in members]
    for item in selected[shard[0]::shard[1]]:
        stem = file_stem(item["symbol"])
        path = folder / f"{stem}-1h-futures.feather"
        rate_path = folder / f"{stem}-1h-funding_rate.feather"
        if path.exists() and rate_path.exists():
            continue
        a, b = _window(item, start_ms, now_ms)
        hourly = klines(exchange, item["symbol"], "60", a, b, HOUR_MS)
        hourly.drop(columns="turnover").to_feather(path)
        for rule, tf in (("4h", "4h"), ("1D", "1d")):
            resample(hourly, rule).to_feather(folder / f"{stem}-{tf}-futures.feather")
        funding(exchange, item["symbol"], a, b).to_feather(rate_path)
        print(f"{item['symbol']:<20} {item['status']:<8} hours={len(hourly)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bybit USDT perpetual history, active and closed.")
    parser.add_argument("command", choices=("instruments", "daily", "pit", "hourly", "listing-funding", "intraday"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", default="20200301")
    parser.add_argument("--pit-start", default="20200401")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--min-age-days", type=int, default=180)
    parser.add_argument("--min-turnover", type=float, default=5e6)
    parser.add_argument("--universe", type=Path)
    parser.add_argument("--shard", default="0/1", help="i/n: this worker takes every n-th contract from i")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    start_ms = int(datetime.strptime(args.start, "%Y%m%d").replace(tzinfo=UTC).timestamp() * 1000)
    universe = args.universe or args.out / "pit.json"
    if args.command == "instruments":
        cmd_instruments(args.out)
    elif args.command == "daily":
        cmd_daily(args.out, start_ms)
    elif args.command == "pit":
        cmd_pit(args.out, args.pit_start, args.top, args.min_age_days, args.min_turnover, universe)
    else:
        index, count = (int(x) for x in args.shard.split("/"))
        if args.command == "listing-funding":
            cmd_listing_funding(args.out, start_ms, (index, count))
        elif args.command == "intraday":
            cmd_intraday(args.out, universe, (index, count))
        else:
            cmd_hourly(args.out, universe, start_ms, (index, count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
