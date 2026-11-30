import gzip
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from research.fetch_archives import bars_bybit, depth_bars
from research.flow import _rules
from research.replicate import block_ci, down_fade, load_bars


def _bybit_bytes(rows: list[tuple]) -> bytes:
    lines = ["timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional"]
    for stamp, side, size, price, trade_id in rows:
        lines.append(f"{stamp},BTCUSDT,{side},{size},{price},Zero,{trade_id},1,1,1")
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="w") as handle:
        handle.write(("\n".join(lines) + "\n").encode())
    return raw.getvalue()


def test_bybit_buy_is_aggressive_and_newest_first_file_keeps_the_open():
    # Newest row is listed first, as in the 2021 public files.
    payload = _bybit_bytes([
        (1_609_459_200 + 800, "Sell", 2, 110, "b"),
        (1_609_459_200 + 10, "Buy", 3, 101, "a"),
        (1_609_459_200, "Buy", 1, 100, "a2"),
    ])
    bars = bars_bybit(payload)
    assert bars.iloc[0]["open"] == 100
    assert bars.iloc[0]["close"] == 110
    assert bars.iloc[0]["taker_buy"] == pytest.approx(4)
    assert bars.iloc[0]["volume"] == pytest.approx(6)


def test_down_fade_matches_the_iteration_21_rule():
    index = pd.date_range("2024-01-01", periods=30, freq="15min", tz="UTC")
    close = np.full(30, 100.0)
    close[10] = 98.0
    frame = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1, "close": close,
        "volume": 10.0, "taker_buy_volume": 8.0,
    }, index=index)
    frame.loc[index[10], "taker_buy_volume"] = 8.0
    own, _ = down_fade(frame)
    reference = {name: mask for name, mask, _ in _rules(frame)}
    assert own.tolist() == reference["divergence_down_fade"].tolist()
    assert own[10]


def test_holdout_bar_is_not_loaded(tmp_path):
    hold = int(pd.Timestamp("2026-02-15", tz="UTC").timestamp() * 1000)
    earlier = hold - 15 * 60 * 1000
    path = tmp_path / "bybit-BTCUSDT.csv"
    path.write_text(
        "date_ms,open,high,low,close,volume,taker_buy\n"
        f"{earlier},1,1,1,1,1,1\n{hold},2,2,2,2,2,2\n",
        encoding="utf-8",
    )
    loaded = load_bars(path)
    assert len(loaded) == 1
    assert loaded.index[0] < pd.Timestamp("2026-02-15", tz="UTC")


def test_block_bootstrap_of_a_positive_shift_stays_above_zero():
    values = np.full(80, 0.01) + np.linspace(-0.002, 0.002, 80)
    interval = block_ci(values, reps=200)
    assert interval["includes_zero"] is False
    assert interval["low"] > 0


def test_depth_uses_the_one_percent_buckets_and_rejects_a_non_cumulative_book():
    body = "timestamp,percentage,depth,notional\n"
    body += "2024-06-01 00:00:06,-5,10,1\n2024-06-01 00:00:06,-1,4,1\n2024-06-01 00:00:06,1,3,1\n"
    body += "2024-06-01 00:14:00,-5,10,1\n2024-06-01 00:14:00,-1,6,1\n2024-06-01 00:14:00,1,2,1\n"
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("d.csv", body)
    bars = depth_bars(raw.getvalue())
    assert bars.iloc[0]["bid1"] == 6
    assert bars.iloc[0]["ask1"] == 2
    assert int(bars.iloc[0]["date_ms"]) > 1_000_000_000_000
    later = body + "2024-06-01 00:16:00,-1,7,1\n2024-06-01 00:16:00,1,1,1\n2024-06-01 00:16:00,-5,12,1\n"
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("d.csv", later)
    split = depth_bars(raw.getvalue())
    assert len(split) == 2
    assert int(split.iloc[1]["date_ms"]) - int(split.iloc[0]["date_ms"]) == 900_000
    bad = body.replace("-5,10,1\n2024-06-01 00:00:06,-1,4", "-5,1,1\n2024-06-01 00:00:06,-1,4")
    bad = bad.replace("-5,10,1\n2024-06-01 00:14:00,-1,6", "-5,1,1\n2024-06-01 00:14:00,-1,6")
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("d.csv", bad)
    with pytest.raises(ValueError):
        depth_bars(raw.getvalue())
