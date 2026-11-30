import json

from research.forward_archive import archive_file
from research.forward_recorder import Recorder
from research.forward_report import disk_forecast, paper_section, render
from research.forward_rules import (
    SymbolState,
    apply_levels,
    depth_notionals,
    execution_fill,
    microprice,
    note_prices,
    pressure_sign,
    ready,
)
from research.lab_keep import service_missing
from research.paper_vah import Book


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
    recorder.states["BTCUSDT"].on_bbo(100, 100.01, 1, 1, received_ms=2000)
    recorder.flush(2)
    recorder.states["BTCUSDT"].on_bbo(110, 110.01, 1, 1, received_ms=3000)
    recorder.flush(3)
    recorder.states["BTCUSDT"].on_bbo(110, 110.01, 1, 1, received_ms=4000)
    recorder.flush(4)
    rows = [json.loads(line) for line in (tmp_path / "outcomes").glob("*.jsonl") for line in line.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["ref_bid"] == 100
    assert rows[0]["out_bid"] == 110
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
    assert ready(0, 13 * 86400, 300, "microprice_deviation") is False
    assert ready(0, 14 * 86400, 299, "microprice_deviation") is False
    assert ready(0, 14 * 86400, 300, "microprice_deviation") is True
    assert ready(0, 14 * 86400, 300, "liquidation_cascade") is False
    assert ready(0, 90 * 86400, 300, "liquidation_cascade") is True
    assert ready(0, 90 * 86400, 300, "liquidation_exhaustion") is True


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
        "hypotheses": {"book_imbalance": {"outcomes": 0, "buckets": 0, "need": 300,
                                         "ready_days": 14, "horizon_seconds": 60}},
        "quality": {"reconnects": {}, "messages": {}, "duplicate_trade_ids": 0,
                    "trade_gaps_or_reversals": 0, "lag_ms": {}, "book_resets": {}, "rss_mb": 1},
        "resources": {"disk_free_gb": 1, "mem_available_gb": 1},
    })
    assert "не считается" in text
    assert "независимых вёдер 0 из 300" in text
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
        5, {"bid": None, "ask": None, "age_ms": None},
    )
    assert still == []
    assert done[0]["gap"] is True
    assert "out_bid" not in done[0]


def test_a_stale_quote_and_a_missed_second_are_not_fills():
    stale, _ = note_prices(
        [{"hypothesis": "x", "symbol": "BTCUSDT", "ref_second": 5, "due_second": 20}],
        5, {"bid": 100, "ask": 100.1, "age_ms": 5000},
    )
    assert stale[0]["gap_reason"] == "stale"
    missed, _ = note_prices(
        [{"hypothesis": "x", "symbol": "BTCUSDT", "ref_second": 5, "due_second": 6,
          "ref_bid": 100, "ref_ask": 100.1}],
        9, {"bid": 130, "ask": 130.1, "age_ms": 100},
    )
    assert missed[0]["gap"] is True
    assert missed[0].get("out_bid") is None


def test_a_long_buys_the_ask_and_pays_the_fee():
    fill = execution_fill(1, {
        "ref_bid": 100, "ref_ask": 101, "out_bid": 100, "out_ask": 101,
        "ref_age_ms": 100, "out_age_ms": 100, "funding": 0.0001,
        "next_funding": 10_000, "ref_second": 1, "due_second": 20,
    })
    assert fill["entry"] == 101
    assert fill["exit"] == 100
    assert fill["fee"] == 0.0011
    assert fill["funding"] == 0
    assert fill["net"] < 0
    assert execution_fill(1, {"ref_bid": 100, "ref_ask": 101}) is None


def test_two_coins_in_one_bucket_are_one_observation(tmp_path):
    recorder = Recorder(tmp_path)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        recorder.pending.append({
            "hypothesis": "microprice_deviation", "symbol": symbol, "signal_second": 1000,
            "direction": 1, "ref_second": 1001, "due_second": 1002, "extra": {},
        })
    for second in (1001, 1002):
        for symbol in ("BTCUSDT", "ETHUSDT"):
            recorder.states[symbol].on_bbo(100, 100.01, 1, 1, received_ms=second * 1000)
        recorder.flush(second)
    assert recorder.outcomes["microprice_deviation"] == 2
    assert len(recorder.buckets["microprice_deviation"]) == 1
    assert ready(0, 14 * 86400, len(recorder.buckets["microprice_deviation"]), "microprice_deviation") is False


def test_archive_restores_the_original_lines(tmp_path):
    source = tmp_path / "2026-11-29.jsonl"
    source.write_text('{"a":1}\n{"b":2}\n', encoding="utf-8")
    dest = tmp_path / "out.parquet"
    info = archive_file(source, dest)
    assert info["rows"] == 2
    import pyarrow.parquet as pq
    lines = pq.read_table(dest).column("line").to_pylist()
    assert lines == ['{"a":1}', '{"b":2}']


def test_disk_forecast_and_a_running_service_is_not_started_again():
    forecast = disk_forecast([
        {"t": 0, "bytes": 0, "free": 100 * 86400},
        {"t": 86400, "bytes": 10, "free": 100 * 86400},
    ])
    assert forecast["days_remaining"] == 100 * 86400 / 10
    assert service_missing(['["python3","-m","research.paper_vah","run","--strategy","vah"]'],
                           ("research.paper_vah", '"vah"')) is False
    assert service_missing(['["python3","-m","research.paper_vah","run","--strategy","squeeze"]'],
                           ("research.paper_vah", '"vah"')) is True


def test_a_restart_does_not_record_the_same_paper_exit_twice(tmp_path):
    book = Book(tmp_path)
    trade = {"symbol": "BTCUSDT", "entry_time": "2026-11-30 00:00:00+00:00", "exit_price": "100", "pnl": "1"}
    book.record(trade)
    book.record(trade)
    again = Book(tmp_path)
    again.record(trade)
    assert len(book.trades_path.read_text(encoding="utf-8").splitlines()) == 2
