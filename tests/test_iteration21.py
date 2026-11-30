import numpy as np
import pandas as pd
import pytest

from research.edge import TAKER, book_frame
from research.hysteresis import hac_t, hysteresis_state, neutral_book
from research.tape_recorder import compact


def test_hysteresis_enters_the_outer_band_and_keeps_a_name_inside_the_wider_band():
    columns = [f"c{i}" for i in range(10)]
    # Bar 0: scores 1..10. Bar 1: the previous best (c9) falls to the 8th rank, still inside 35%.
    scores = pd.DataFrame([
        list(range(1, 11)),
        [1, 2, 3, 4, 5, 6, 10, 9, 8, 7],
    ], columns=columns)
    eligible = scores.notna()
    state = hysteresis_state(scores, eligible)
    assert state.loc[0, "c9"] == 1
    assert state.loc[0, "c8"] == 1
    assert state.loc[0, "c0"] == -1
    assert state.loc[1, "c9"] == 1
    weights = neutral_book(state)
    assert weights.loc[0].sum() == pytest.approx(0)
    assert weights.loc[0].clip(lower=0).sum() == pytest.approx(0.5)
    assert weights.loc[0, "c9"] == pytest.approx(0.25)


def test_a_name_outside_the_hold_band_is_dropped_and_does_not_flip_in_the_same_bar():
    columns = [f"c{i}" for i in range(10)]
    worst = list(range(10, 0, -1))
    scores = pd.DataFrame([
        list(range(1, 11)),
        worst,
        worst,
    ], columns=columns)
    state = hysteresis_state(scores, scores.notna())
    assert state.loc[0, "c9"] == 1
    assert state.loc[1, "c9"] == 0
    assert state.loc[2, "c9"] == -1


def test_equal_fees_charge_turnover_once_per_unit():
    dates = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    close = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=dates)
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=dates)
    funding = pd.DataFrame(0.0, index=dates, columns=["A"])
    frame = book_frame(weights, close, funding, TAKER, TAKER)
    assert frame["cost"].iloc[1] == pytest.approx(frame["turnover"].iloc[1] * TAKER)
    assert frame["cost"].iloc[2] == pytest.approx(frame["turnover"].iloc[2] * TAKER)


def test_hac_t_of_a_constant_shift_is_large():
    values = np.full(200, 0.01) + np.random.default_rng(0).normal(0, 0.001, 200)
    assert hac_t(values) > 5


def test_tape_keeps_the_trade_id_and_receive_time():
    rows = compact({"topic": "publicTrade.BTCUSDT", "data": [
        {"s": "BTCUSDT", "S": "Buy", "v": "0.1", "p": "100", "T": 5, "i": "99"},
    ]}, received_ms=7)
    assert rows[0]["id"] == "99"
    assert rows[0]["received"] == 7


def test_quantile_does_not_use_the_current_bar():
    from research.flow import _past_quantile, _rules

    index = pd.date_range("2024-01-01", periods=600, freq="15min", tz="UTC")
    frame = pd.DataFrame({
        "open": 100.0, "high": 101.0, "low": 99.0, "close": np.linspace(100, 106, 600),
        "volume": 1.0, "taker_buy_volume": 0.4,
    }, index=index)
    spiked = frame.copy()
    spiked.iloc[550, spiked.columns.get_loc("volume")] = 1_000_000
    before = _past_quantile(frame["volume"], 0.99)
    after = _past_quantile(spiked["volume"], 0.99)
    assert after.iloc[550] == pytest.approx(before.iloc[550])
    assert after.iloc[:550].equals(before.iloc[:550])
    masks = {name: mask for name, mask, _ in _rules(spiked)}
    plain = {name: mask for name, mask, _ in _rules(frame)}
    assert masks["activity_follow"][549] == plain["activity_follow"][549]
    assert len(_rules(frame)) == 14


def test_trade_enters_next_bar_and_does_not_overlap_a_longer_hold():
    from research.flow import _trades

    index = pd.date_range("2024-01-01", periods=8, freq="15min", tz="UTC")
    opens = np.array([100, 100, 110, 120, 130, 140, 150, 160], dtype=float)
    mask = np.zeros(8, dtype=bool)
    mask[0] = True
    mask[1] = True
    mask[2] = True
    direction = np.ones(8)
    rows = _trades(mask, direction, opens, 2, np.zeros(8), index)
    assert [row["time"] for row in rows] == [index[0], index[2]]
    assert rows[0]["gross"] == pytest.approx(120 / 100 - 1)
    assert rows[0]["net"] == pytest.approx(rows[0]["gross"] - 0.0011)


def test_funding_in_the_hold_is_charged_to_a_long():
    from research.flow import _trades, funding_per_bar

    index = pd.date_range("2024-01-01 07:00", periods=3, freq="h", tz="UTC")
    funding = pd.Series([0.0001], index=pd.DatetimeIndex([index[1]]))
    per_bar = funding_per_bar(funding, index)
    assert per_bar[0] == 0
    assert per_bar[1] == pytest.approx(0.0001)
    rows = _trades(np.array([True, False, False]), np.ones(3), np.array([100.0, 100.0, 100.0]), 1,
                   per_bar, index)
    assert rows[0]["net"] == pytest.approx(-0.0011 - 0.0001)


def test_holdout_bar_is_dropped_before_the_grid(tmp_path):
    import zipfile

    from research.edge import HOLDOUT_START
    from research.flow import load_klines

    hold = int(HOLDOUT_START.timestamp() * 1000)
    earlier = hold - 15 * 60 * 1000
    raw = f"{earlier},1,1,1,1,10,{earlier},1,1,4,1,0\n{hold},2,2,2,2,10,{hold},1,1,4,1,0\n"
    path = tmp_path / "BTCUSDT-15m-2026-02.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("k.csv", raw)
    loaded = load_klines(tmp_path, "BTCUSDT", "15m")
    assert len(loaded) == 1
    assert loaded.index[0] < HOLDOUT_START


def test_buyer_maker_true_is_a_sell(tmp_path):
    import zipfile

    from research.flow import _scan_agg

    header = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
    body = "1,100,2,1,1,1717200000000,true\n2,100,5,2,2,1717200001000,false\n2,100,9,2,2,1717200002000,false\n"
    path = tmp_path / "BTCUSDT-aggTrades-2024-06.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.csv", header + body)
    scanned = _scan_agg(path, 100_000)
    hour = 1717200000000 // 3_600_000 * 3_600_000
    assert scanned["buys"][hour] == pytest.approx(5 + 9)
    assert scanned["duplicate_ids"] >= 1
    assert scanned["large_buy"] == {}


def test_same_bar_lead_cannot_pass():
    from research.flow import _windowed

    def block(start: str) -> list[dict]:
        stamp = pd.Timestamp(start, tz="UTC")
        return [{
            "time": stamp + pd.Timedelta(hours=5 * i),
            "gross": 0.02 + (i % 5) * 0.0001,
            "net": 0.01 + (i % 5) * 0.0001,
            "stress": 0.005 + (i % 5) * 0.0001,
            "symbol": "BTCUSDT",
        } for i in range(40)]

    rows = block("2023-06-01") + block("2025-06-01")
    blocked = _windowed(rows, 3.0, reachable=False)
    assert blocked["development"]["mean_net"] > 0
    assert blocked["passed"] is False
    assert _windowed(rows, 3.0, reachable=True)["passed"] is True


def test_forward_return_starts_at_the_next_open():
    from research.flow import _forward

    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    opens = pd.Series([100.0, 110.0, 121.0, 130.0], index=index)
    assert _forward(opens).iloc[0] == pytest.approx(121 / 110 - 1)


def test_tape_audit_counts_duplicates_gaps_and_liquidation_fields(tmp_path):
    from research.tape_recorder import audit

    path = tmp_path / "2026-11-30.jsonl"
    rows = [
        {"kind": "trade", "symbol": "BTCUSDT", "side": "Buy", "size": "1", "price": "10", "time": 1_000, "id": "1", "received": 1_050},
        {"kind": "trade", "symbol": "BTCUSDT", "side": "Buy", "size": "1", "price": "10", "time": 1_000, "id": "1", "received": 1_050},
        {"kind": "trade", "symbol": "BTCUSDT", "side": "Sell", "size": "1", "price": "10", "time": 400_000, "id": "4", "received": 400_100},
        {"kind": "liquidation", "symbol": "BTCUSDT", "side": "Sell", "size": "2", "price": "9", "time": 5_000, "id": None, "received": 5_100},
    ]
    path.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = audit(tmp_path)
    assert report["rows"] == 4
    assert report["duplicate_ids"] == 1
    assert report["duplicate_prints"] == 1
    assert report["trade_gaps_over_5min"]["BTCUSDT"] == 1
    assert report["trade_id_holes_after_ids_started"]["BTCUSDT"]["missing_ids"] == 2
    assert report["liquidation"]["rows"] == 1
    assert report["liquidation"]["missing"] == {}
    assert report["receive_minus_event_ms"]["p50"] == 50
