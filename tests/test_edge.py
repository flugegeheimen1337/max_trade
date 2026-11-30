import pandas as pd
import pytest

from research.edge import (
    HOLDOUT_START,
    adverse_selection,
    book_frame,
    hold_after,
    penetrate,
    quintile_weights,
    train_rows,
    turn_amounts,
)
from research.tape_recorder import compact, topics


def test_quintile_is_long_the_top_fifth_and_short_the_bottom():
    score = pd.DataFrame([list(range(1, 11))], columns=[f"c{i}" for i in range(10)])
    weights = quintile_weights(score, score.notna())
    assert weights.loc[0, ["c8", "c9"]].tolist() == [0.25, 0.25]
    assert weights.loc[0, ["c0", "c1"]].tolist() == [-0.25, -0.25]
    assert weights.loc[0].sum() == 0
    assert weights.loc[0].abs().sum() == 1

    short = pd.DataFrame([list(range(9))], columns=[f"c{i}" for i in range(9)])
    assert quintile_weights(short, short.notna()).loc[0].sum() == 0


def test_a_flip_pays_to_close_the_old_side_and_open_the_new():
    prev = pd.DataFrame([[0.0, 0.5, 0.5]])
    held = pd.DataFrame([[0.5, 0.2, -0.4]])
    opened, closed = turn_amounts(prev, held)
    assert opened.iloc[0].tolist() == [0.5, 0.0, 0.4]
    assert closed.iloc[0].tolist() == [0.0, 0.3, 0.5]


def test_yesterdays_weight_earns_todays_return_and_not_the_signal_bar():
    dates = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    close = pd.DataFrame({"BTC/USDT:USDT": [100.0, 110.0, 110.0]}, index=dates)
    weights = pd.DataFrame({"BTC/USDT:USDT": [1.0, 0.0, 0.0]}, index=dates)
    funding = pd.DataFrame(0.0, index=dates, columns=close.columns)
    frame = book_frame(weights, close, funding, entry_fee=0.0002, exit_fee=0.00055)
    assert frame["gross"].iloc[1] == pytest.approx(0.1)
    assert frame["gross"].iloc[0] == 0
    assert frame["gross"].iloc[2] == 0
    assert frame["cost"].iloc[1] == 0.0002
    assert frame["cost"].iloc[2] == 0.00055


def test_a_limit_needs_one_basis_point_of_penetration_not_a_touch():
    dates = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    weights = pd.DataFrame({"A": [1.0, 0.0]}, index=dates)
    close = pd.DataFrame({"A": [100.0, 100.0]}, index=dates)
    touched = penetrate(weights, close, pd.DataFrame({"A": [100.0, 100.0]}, index=dates),
                        pd.DataFrame({"A": [101.0, 101.0]}, index=dates))
    assert touched.iloc[0, 0] == 0
    filled = penetrate(weights, close, pd.DataFrame({"A": [100.0, 99.98]}, index=dates),
                       pd.DataFrame({"A": [101.0, 101.0]}, index=dates))
    assert filled.iloc[0, 0] == 1


def test_hold_starts_on_the_signal_bar_and_does_not_reopen_inside_it():
    signal = pd.DataFrame({"A": [True, True, True, False, False]})
    held = hold_after(signal, 3)
    assert held["A"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]


def test_training_stops_before_the_label_bar_and_before_the_holdout():
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    safe = train_rows(index, pd.Timestamp("2024-01-03", tz="UTC"))
    assert safe.tolist() == [True, False, False, False]
    assert HOLDOUT_START == pd.Timestamp("2026-02-15", tz="UTC")


def test_adverse_selection_splits_filled_and_missed_names():
    dates = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    weights = pd.DataFrame({"A": [1.0, 0.0], "B": [1.0, 0.0]}, index=dates)
    filled = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 0.0]}, index=dates)
    close = pd.DataFrame({"A": [100.0, 110.0], "B": [100.0, 90.0]}, index=dates)
    report = adverse_selection(weights, filled, close)
    assert report["long_filled"]["n"] == 1
    assert report["long_filled"]["mean"] == pytest.approx(0.1)
    assert report["long_missed"]["mean"] == pytest.approx(-0.1)


def test_tape_keeps_trades_and_liquidations_and_ignores_the_rest():
    assert topics(["BTCUSDT"]) == ["publicTrade.BTCUSDT", "allLiquidation.BTCUSDT"]
    rows = compact({"topic": "publicTrade.BTCUSDT", "data": [
        {"s": "BTCUSDT", "S": "Buy", "v": "0.1", "p": "100", "T": 1},
    ]})
    assert rows == [{"kind": "trade", "symbol": "BTCUSDT", "side": "Buy", "size": "0.1", "price": "100", "time": 1}]
    assert compact({"op": "subscribe", "success": True}) == []
