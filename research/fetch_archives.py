"""Download public trade and depth archives and reduce them to 15-minute bars.

Days on or after the holdout are not requested. Raw files are not kept.
A day that already has a part file is skipped, so a stopped run can continue.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT")
START = date(2021, 1, 1)
DEPTH_START = date(2023, 1, 1)
END = date(2026, 2, 14)
BAR_MS = 900_000
OKX = {
    "BTCUSDT": "BTC-USDT-SWAP",
    "ETHUSDT": "ETH-USDT-SWAP",
    "SOLUSDT": "SOL-USDT-SWAP",
    "XRPUSDT": "XRP-USDT-SWAP",
    "DOGEUSDT": "DOGE-USDT-SWAP",
    "BNBUSDT": "BNB-USDT-SWAP",
}


def days(start: date, end: date) -> list[date]:
    out = []
    cursor = start
    while cursor <= end:
        out.append(cursor)
        cursor += timedelta(days=1)
    return out


def _get(url: str) -> bytes | None:
    request = Request(url, headers={"User-Agent": "max-trade-research"})
    try:
        with urlopen(request, timeout=90) as response:
            return response.read()
    except HTTPError as error:
        if error.code == 404:
            return None
        raise


def _bucket(timestamps_ms: pd.Series) -> pd.Series:
    return (timestamps_ms.astype("int64") // BAR_MS) * BAR_MS


def _epoch_ms(stamps: pd.Series) -> pd.Series:
    """Milliseconds since the epoch. Pandas 3 stores datetimes in microseconds."""
    raw = stamps.astype("int64")
    sample = abs(float(raw.iloc[0])) if len(raw) else 0.0
    if sample >= 1e17:
        return raw // 1_000_000
    if sample >= 1e14:
        return raw // 1_000
    if sample >= 1e11:
        return raw
    return raw * 1_000


def bars_from_trades(frame: pd.DataFrame, time_ms: pd.Series, buy: pd.Series) -> pd.DataFrame:
    """OHLC and aggressive-buy volume. Files may be newest-first, so time is sorted here."""
    work = pd.DataFrame({
        "time": time_ms.to_numpy(dtype=float),
        "price": frame["price"].to_numpy(dtype=float),
        "size": frame["size"].to_numpy(dtype=float),
        "buy": buy.to_numpy(dtype=float),
    }).sort_values("time", kind="mergesort")
    grouped = pd.DataFrame({
        "bucket": _bucket(work["time"]),
        "price": work["price"],
        "size": work["size"],
        "buy": work["buy"] * work["size"],
    })
    out = grouped.groupby("bucket", sort=True).agg(
        open=("price", "first"), high=("price", "max"), low=("price", "min"), close=("price", "last"),
        volume=("size", "sum"), taker_buy=("buy", "sum"),
    )
    return out.reset_index().rename(columns={"bucket": "date_ms"})


def bars_bybit(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(payload), compression="gzip",
                        usecols=["timestamp", "side", "size", "price", "trdMatchID"])
    frame = frame.drop_duplicates("trdMatchID")
    stamp = frame["timestamp"].astype(float)
    millis = stamp.where(stamp > 1_000_000_000_000, stamp * 1000.0)
    buy = frame["side"].astype(str).str.lower().eq("buy")
    return bars_from_trades(frame, millis, buy)


def bars_okx(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = archive.namelist()[0]
        frame = pd.read_csv(archive.open(name), usecols=["trade_id", "side", "price", "size", "created_time"])
    frame = frame.drop_duplicates("trade_id")
    buy = frame["side"].astype(str).str.lower().eq("buy")
    return bars_from_trades(frame, frame["created_time"], buy)


def depth_bars(payload: bytes) -> pd.DataFrame:
    """Last snapshot in each 15-minute bar of the cumulative 1% bid and ask depth."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = archive.namelist()[0]
        frame = pd.read_csv(archive.open(name))
    frame["percentage"] = frame["percentage"].astype(int)
    near = frame[frame["percentage"].isin([-1, 1])].copy()
    if near.empty:
        return pd.DataFrame(columns=["date_ms", "bid1", "ask1"])
    med = frame.groupby("percentage")["depth"].median()
    if -5 in med.index and -1 in med.index and float(med.loc[-5]) < float(med.loc[-1]):
        raise ValueError("bookDepth at 5% is smaller than at 1%; it is not cumulative")
    near["stamp"] = pd.to_datetime(near["timestamp"], utc=True)
    near["date_ms"] = _bucket(_epoch_ms(near["stamp"]))
    last = near.sort_values("stamp").groupby(["date_ms", "percentage"], sort=True)["depth"].last().unstack()
    out = pd.DataFrame({
        "date_ms": last.index.astype("int64"),
        "bid1": last.get(-1),
        "ask1": last.get(1),
    }).dropna()
    return out.reset_index(drop=True)


def _part(root: Path, symbol: str, day: date) -> Path:
    return root / symbol / f"{day.isoformat()}.csv"


def _store(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _one(kind: str, symbol: str, day: date, root: Path) -> str:
    path = _part(root, symbol, day)
    if path.exists():
        return "skip"
    if kind == "bybit":
        url = f"https://public.bybit.com/trading/{symbol}/{symbol}{day.isoformat()}.csv.gz"
        payload = _get(url)
        frame = None if payload is None else bars_bybit(payload)
    elif kind == "okx":
        name = OKX[symbol]
        stamp = day.strftime("%Y%m%d")
        url = f"https://static.okx.com/cdn/okex/traderecords/trades/daily/{stamp}/{name}-trades-{day.isoformat()}.zip"
        payload = _get(url)
        frame = None if payload is None else bars_okx(payload)
    else:
        url = ("https://data.binance.vision/data/futures/um/daily/bookDepth/"
               f"{symbol}/{symbol}-bookDepth-{day.isoformat()}.zip")
        payload = _get(url)
        frame = None if payload is None else depth_bars(payload)
    if frame is None:
        _store(path, pd.DataFrame())
        return "miss"
    _store(path, frame)
    return "ok"


def merge(root: Path, symbol: str) -> pd.DataFrame:
    frames = []
    for path in sorted((root / symbol).glob("*.csv")):
        if path.stat().st_size < 10:
            continue
        frame = pd.read_csv(path)
        if not frame.empty and "date_ms" in frame.columns:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates("date_ms").sort_values("date_ms")
    return out


def run(kind: str, out: Path, workers: int) -> None:
    start = DEPTH_START if kind == "depth" else START
    root = out / kind
    jobs = [(symbol, day) for symbol in SYMBOLS for day in days(start, END)]
    counts = {"ok": 0, "miss": 0, "skip": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_one, kind, symbol, day, root): (symbol, day) for symbol, day in jobs}
        done = 0
        for future in as_completed(futures):
            symbol, day = futures[future]
            try:
                status = future.result()
            except (URLError, HTTPError, TimeoutError, zipfile.BadZipFile, pd.errors.ParserError) as error:
                print(f"retry {symbol} {day} {error!r}", flush=True)
                status = _one(kind, symbol, day, root)
            counts[status] = counts.get(status, 0) + 1
            done += 1
            if done % 100 == 0:
                print(kind, done, counts, flush=True)
    for symbol in SYMBOLS:
        merged = merge(root, symbol)
        target = out / f"{kind}-{symbol}.csv"
        merged.to_csv(target, index=False)
        print(kind, symbol, len(merged), flush=True)
    print(kind, "DONE", counts, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch public archives down to 15-minute bars.")
    parser.add_argument("--kind", choices=("bybit", "okx", "depth"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    run(args.kind, args.out, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
