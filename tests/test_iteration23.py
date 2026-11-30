import json

from research.forward_recorder import Recorder
from research.forward_report import paper_section, render
from research.forward_rules import (
    SymbolState,
    apply_levels,
    depth_notionals,
    microprice,
    note_prices,
    pressure_sign,
    ready,
)


def _book(state: SymbolState, bid: float, ask: float, bid_size: float = 20, ask_size: float = 1) -> None:
    state.on_bbo(bid, ask, bid_size, ask_size)


def test_microprice_leans_toward_the_thicker_side():
    value = microprice(100, 100.04, 100, 1)
    assert value > 100.03


def test_book_delta_deletes_a_zero_and_a_snapshot_replaces():
    book = apply_levels({}, [["100", "2"], ["99", "1"]], snapshot=True)
    book = apply_levels(book, [["100", "0"]], snapshot=False)
    assert 100.0 not in book
    replaced = apply_levels(book, [["101", "3"]], snapshot=True)
    assert list(replaced) == [101.0]


def test_depth_keeps_only_the_band_around_the_mid():
    bids = {100.0: 1.0, 99.6: 2.0}
    asks = {100.1: 1.0, 100.4: 2.0}
    near_bid, near_ask, wide_bid, wide_ask = depth_notionals(bids, asks)
    assert near_bid == 100.0
    assert wide_bid > near_bid
    assert near_ask < 120.0 * 50


def test_liquidation_buy_is_a_long_being_closed_and_the_fade_is_the_other_way():
    state = SymbolState("BTCUSDT", depth=True)
    state.liq_p99 = 10
    for second in range(60):
        _book(state, 100, 100.01)
        state.close_second(second)
    _book(state, 98, 98.01)
    state.on_liquidation("Buy", 50)
    _, signals = state.close_second(60)
    by_name = {item["hypothesis"]: item for item in signals}
    assert by_name["liquidation_cascade"]["direction"] == -1
    assert by_name["liquidation_exhaustion"]["direction"] == 1
    assert by_name["liquidation_cascade"]["ref_second"] == 61


def test_no_liquidation_signal_before_the_threshold_exists():
    state = SymbolState("BTCUSDT", depth=True)
    for second in range(60):
        _book(state, 100, 100.01)
        state.close_second(second)
    _book(state, 98, 98.01)
    state.on_liquidation("Buy", 50)
    _, signals = state.close_second(60)
    assert signals == []


def test_imbalance_and_microprice_use_the_book_not_the_next_price():
    state = SymbolState("BTCUSDT", depth=True)
    for second in range(60):
        _book(state, 100, 100.04, 100, 1)
        state.on_depth((100.0, 10.0, 100.0, 10.0))
        state.close_second(second)
    _book(state, 100, 100.04, 100, 1)
    state.on_depth((100.0, 10.0, 100.0, 10.0))
    _, signals = state.close_second(60)
    by_name = {item["hypothesis"]: item for item in signals}
    assert by_name["book_imbalance"]["direction"] == 1
    assert by_name["microprice_deviation"]["direction"] == 1
    _book(state, 130, 130.04, 100, 1)
    _, later = state.close_second(61)
    assert all(item["signal_second"] != 60 or item["ref_second"] == 61 for item in signals)
    assert all(item["signal_second"] == 61 for item in later)


def test_fill_uses_the_next_second_not_the_signal_second(tmp_path):
    recorder = Recorder(tmp_path)
    recorder.pending.append({
        "hypothesis": "microprice_deviation", "symbol": "BTCUSDT", "signal_second": 1,
        "direction": 1, "ref_second": 2, "due_second": 4, "extra": {},
    })
    recorder.states["BTCUSDT"].on_bbo(100, 100.01, 1, 1)
    recorder.flush(2)
    recorder.states["BTCUSDT"].on_bbo(110, 110.01, 1, 1)
    recorder.flush(3)
    recorder.flush(4)
    rows = [json.loads(line) for line in (tmp_path / "outcomes").glob("*.jsonl") for line in line.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["ref_mid"] < 101
    assert rows[0]["out_mid"] > 109
    assert "net" not in rows[0]
    assert rows[0]["gap"] is False


def test_invalid_side_is_counted_and_sell_pressure_is_positive():
    state = SymbolState("BTCUSDT", depth=False)
    state.on_liquidation("Hold", 1)
    assert state.invalid_sides == 1
    assert pressure_sign(1, 5) == 1
    assert pressure_sign(5, 1) == -1


def test_readiness_needs_both_the_count_and_the_calendar():
    assert ready(0, 13 * 86400, 300) is False
    assert ready(0, 14 * 86400, 299) is False
    assert ready(0, 14 * 86400, 300) is True


def test_report_counts_paper_and_does_not_score_hypotheses(tmp_path):
    folder = tmp_path / "paper" / "squeeze"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps({
        "started": "2026-11-28 20:00:00+00:00", "last_hour": "2026-11-30 12:00:00+00:00",
        "equity": 998.0, "peak": 1000.0, "stopped": None,
        "open": [{"symbol": "JCTUSDT", "entry_price": 0.001, "direction": -1, "notional": 50.0}],
    }), encoding="utf-8")
    (folder / "trades.csv").write_text(
        "notional,funding,pnl\n50,0.0001,-1.0\n", encoding="utf-8")
    (tmp_path / "paper" / "vah").mkdir()
    (tmp_path / "paper" / "vah" / "state.json").write_text(
        json.dumps({"equity": 1000, "peak": 1000, "open": [], "stopped": None}), encoding="utf-8")
    books = paper_section(tmp_path, {"JCTUSDT": 0.0011})
    text = render({
        "generated_at": "2026-11-30T17:00:00+04:00",
        "ready": [],
        "paper": books,
        "hypotheses": {"book_imbalance": {"outcomes": 0, "need": 300, "horizon_seconds": 60}},
        "quality": {"reconnects": {}, "messages": {}, "duplicate_trade_ids": 0,
                    "trade_gaps_or_reversals": 0, "lag_ms": {}, "book_resets": {}, "rss_mb": 1},
        "resources": {"disk_free_gb": 1, "mem_available_gb": 1},
    })
    assert "не считается" in text
    assert "book_imbalance: наблюдений 0 из 300" in text
    assert books["squeeze"]["unrealized_price_pnl"] < 0
    assert "mean" not in text


def test_duplicate_trade_id_is_not_stored_twice(tmp_path):
    recorder = Recorder(tmp_path)
    message = {"topic": "publicTrade.BTCUSDT", "data": [
        {"s": "BTCUSDT", "S": "Buy", "v": "1", "p": "100", "T": 1000, "i": "same"}]}
    recorder.market(message, 1.0)
    recorder.market(message, 1.1)
    assert recorder.duplicates == 1
    trade_file = next((tmp_path / "trades").glob("*.jsonl"))
    lines = trade_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_a_gap_in_the_reference_second_is_not_a_zero_return():
    done, still = note_prices(
        [{"hypothesis": "x", "symbol": "BTCUSDT", "ref_second": 5, "due_second": 20}],
        5, None, None, None,
    )
    assert still == []
    assert done[0]["gap"] is True
    assert "out_mid" not in done[0]
