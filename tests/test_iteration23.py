import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from research.forward_archive import archive_file, check_manifest, restore_file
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
from research.lab_keep import acquire_keeper, notify, record_alert, service_missing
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
    assert books["squeeze"]["equity_full"] < books["squeeze"]["equity"]
    assert "mean" not in text
    assert "Реализованный PnL" in text


def test_quality_windows_are_listed_and_not_scored(tmp_path):
    from research.forward_report import quality_windows
    folder = tmp_path / "forward" / "reports"
    folder.mkdir(parents=True)
    (folder / "quality-24h.md").write_text("written\n", encoding="utf-8")
    rows = quality_windows(tmp_path, 1796899089 + 24 * 3600)
    by_name = {row["name"]: row for row in rows}
    assert by_name["24h"]["due_reached"] is True
    assert by_name["24h"]["file_written"] is True
    assert by_name["24h"]["scored"] is False
    assert by_name["48h"]["due_reached"] is False
    assert by_name["48h"]["file_written"] is False
    assert by_name["14d"]["scored"] is False
    text = render({
        "generated_at": "2026-12-11T15:00:00+04:00",
        "ready": [],
        "paper": {},
        "hypotheses": {},
        "quality": {"reconnects": {}, "messages": {}, "duplicate_trade_ids": 0,
                    "trade_gaps_or_reversals": 0, "lag_ms": {}, "book_resets": {}, "rss_mb": 1},
        "resources": {"disk_free_gb": 1, "mem_available_gb": 1, "docker": ["collector 1.0% 10MiB"]},
        "quality_windows": rows,
        "polymarket": {
            "protocols": [{
                "protocol_version": "ms-60", "valid_pct": 0.5,
                "independent_events": 3, "effective_sample_size": 2.0,
                "ready_to_evaluate": False,
            }],
            "signal_to_result_s": {"ms-60": {"n": 2, "min_s": 60, "p50_s": 60, "max_s": 61}},
            "bybit_freshness": {"pct_within_5s": 0.0, "pct_within_15s": 0.1, "samples": 10},
            "reconnects": {"closes": 1, "p50_s": 3.5},
            "external": {"deribit": {"ok": 1, "error": 0}},
            "arbitrage": {"after_all_costs": 167},
            "resources": {"rss_mb": 40, "loadavg": ["0.2"], "mem_available_gb": 8,
                          "disk_free_gb": 10, "scanner_books": 150, "scanner_orders": 0},
        },
    })
    assert "файл записан True" in text
    assert "доходность не считалась" in text
    assert "ms-60" in text
    assert "50.0%" in text
    assert "Пороги не снижались" in text
    assert "Процесс: collector" in text
    assert "mean" not in text


def test_a_broken_signal_line_does_not_stop_the_restart(tmp_path):
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    folder = tmp_path / "signals"
    folder.mkdir()
    line = json.dumps({"hypothesis": "microprice_deviation", "symbol": "BTCUSDT", "due_second": 50})
    (folder / f"{day}.jsonl").write_bytes((line + "\n").encode() + b"\x00\x00\x00\n")
    recorder = Recorder(tmp_path)
    assert recorder.states["BTCUSDT"].suppress["microprice_deviation"] == 50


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
        "signal_second": 0, "ref_bid": 100, "ref_ask": 101, "out_bid": 100, "out_ask": 101,
        "ref_age_ms": 100, "out_age_ms": 100, "funding": 0.0001,
        "next_funding": 10_000, "ref_second": 1, "due_second": 20,
    })
    assert fill["entry"] == 101
    assert fill["exit"] == 100
    assert fill["fee"] == 0.0011
    assert fill["funding"] == 0
    assert fill["net"] < 0
    assert execution_fill(1, {"ref_bid": 100, "ref_ask": 101}) is None


def test_funding_inside_the_hold_and_the_fill_waits_one_second():
    quote = {
        "signal_second": 0, "ref_second": 1, "due_second": 20,
        "ref_bid": 100, "ref_ask": 101, "out_bid": 100, "out_ask": 101,
        "ref_age_ms": 100, "out_age_ms": 100, "funding": 0.0001, "next_funding": 10,
    }
    long = execution_fill(1, quote)
    short = execution_fill(-1, quote)
    assert long["funding"] == -0.0001
    assert short["funding"] == 0.0001
    assert long["fee"] == short["fee"] == 0.0011
    assert short["entry"] == 100
    assert short["exit"] == 101
    assert execution_fill(1, dict(quote, ref_second=0)) is None
    assert execution_fill(1, dict(quote, out_age_ms=3001)) is None
    assert execution_fill(1, dict(quote, funding=None)) is None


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
    dest = tmp_path / "archive" / "book" / "2026-11-29.parquet"
    info = archive_file(source, dest)
    assert info["rows"] == 2
    source.unlink()
    restored = tmp_path / "restored.jsonl"
    assert restore_file(dest, restored, info["sha256"])["rows"] == 2
    assert restored.read_text(encoding="utf-8") == '{"a":1}\n{"b":2}\n'
    try:
        restore_file(dest, tmp_path / "bad.jsonl", "0" * 64)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a wrong hash was accepted")
    assert not (tmp_path / "bad.jsonl").exists()
    manifest = tmp_path / "archive" / "manifest.jsonl"
    stored = dict(info)
    stored["archive"] = "/freqtrade/user_data/research/archive/book/2026-11-29.parquet"
    manifest.write_text(json.dumps(stored) + "\n", encoding="utf-8")
    assert check_manifest(tmp_path)[0]["ok"] is True
    stored["sha256"] = "0" * 64
    manifest.write_text(json.dumps(stored) + "\n", encoding="utf-8")
    assert check_manifest(tmp_path)[0]["ok"] is False


def test_an_id_older_than_the_saved_tail_is_still_a_duplicate(tmp_path):
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    folder = tmp_path / "trades"
    folder.mkdir()
    path = folder / f"{day}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "old-id", "s": "BTCUSDT"}) + "\n")
        handle.write("x" * 9_000_000 + "\n")
    message = {"topic": "publicTrade.BTCUSDT", "data": [
        {"s": "BTCUSDT", "S": "Buy", "v": "1", "p": "100", "T": 1000, "i": "old-id"}]}
    recorder = Recorder(tmp_path)
    recorder.market(message, 2.0)
    assert recorder.duplicates == 1
    assert sum("old-id" in line for line in path.read_text(encoding="utf-8").splitlines()) == 1
    path.write_text('{"id":"fresh"}\n', encoding="utf-8")
    again = Recorder(tmp_path)
    again.market(message, 3.0)
    assert again.duplicates == 1


def test_two_keepers_cannot_hold_the_lock(tmp_path):
    path = tmp_path / "forward" / "keeper.pid"
    held = acquire_keeper(path)
    assert held is not None
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from research.lab_keep import acquire_keeper\n"
        "sys.exit(0 if acquire_keeper(Path(sys.argv[1])) is None else 1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code, str(path)], env=env, check=False)
    assert result.returncode == 0
    held.close()
    again = acquire_keeper(path)
    assert again is not None
    again.close()


def test_telegram_file_sends_disk_and_keeper_warnings(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    research = tmp_path / "research"
    record_alert(research, "keeper", "Сторож остановил цикл: RuntimeError('x')")
    record_alert(research, "keeper", "Сторож остановил цикл: RuntimeError('x')")
    samples = research / "forward" / "disk_samples.jsonl"
    samples.write_text('{"t":0,"bytes":0,"free":1000}\n{"t":86400,"bytes":100,"free":1000}\n', encoding="utf-8")
    ready = research / "forward" / "ready.jsonl"
    ready.write_text(json.dumps({"hypothesis": "microprice_deviation", "buckets": 300}) + "\n", encoding="utf-8")
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            seen.append((self.path, self.rfile.read(length)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        notify(research)
        assert seen == []
        assert (research / "forward" / "alerts.jsonl").read_text(encoding="utf-8").count("Сторож") == 1
        assert "Диск" in (research / "forward" / "alerts.jsonl").read_text(encoding="utf-8")
        state = json.loads((research / "forward" / "notify.json").read_text(encoding="utf-8"))
        assert state["telegram"] == "not_configured"
        assert state["ready"] == []
        (research / "telegram.env").write_text(
            "TELEGRAM_BOT_TOKEN=test-token\nTELEGRAM_CHAT_ID=42\n", encoding="utf-8")
        monkeypatch.setattr(
            "research.lab_keep.TELEGRAM_URL",
            f"http://127.0.0.1:{server.server_address[1]}/bot{{token}}/sendMessage",
        )
        notify(research)
    finally:
        server.shutdown()
    texts = [json.loads(body)["text"] for _, body in seen]
    assert any(text.startswith("Сторож") for text in texts)
    assert any(text.startswith("Диск") for text in texts)
    assert any("Доходность не считалась" in text for text in texts)
    assert any("не разрешает оценку" in text for text in texts)
    assert all(json.loads(body)["chat_id"] == "42" for _, body in seen)
    assert all(path.startswith("/bottest-token/sendMessage") for path, _ in seen)


def test_disk_forecast_and_a_running_service_is_not_started_again():
    forecast = disk_forecast([
        {"t": 0, "bytes": 0, "free": 100 * 86400},
        {"t": 86400, "bytes": 10, "free": 100 * 86400},
    ])
    assert forecast["days_remaining"] == 100 * 86400 / 10
    both = disk_forecast([
        {"t": 0, "bytes": 0, "poly_bytes": 0, "free": 100 * 86400},
        {"t": 86400, "bytes": 10, "poly_bytes": 90, "free": 100 * 86400},
    ])
    assert both["days_remaining"] == 100 * 86400 / 100
    mixed = disk_forecast([
        {"t": 0, "bytes": 0, "free": 100 * 86400},
        {"t": 86400, "bytes": 10, "poly_bytes": 90, "free": 100 * 86400},
    ])
    assert mixed["days_remaining"] == 100 * 86400 / 10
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


def test_a_later_quote_does_not_fill_an_earlier_second():
    state = SymbolState("BTCUSDT", depth=False)
    state.on_bbo(130, 130.1, 1, 1, received_ms=3154)
    missed, _ = state.close_second(2)
    assert missed["fresh"] is False
    assert missed["bid"] is None
    kept, _ = state.close_second(3)
    assert kept["fresh"] is True
    assert kept["bid"] == 130
    state.on_bbo(100, 100.1, 1, 1, received_ms=4000)
    state.on_bbo(140, 140.1, 1, 1, received_ms=5120)
    own, _ = state.close_second(4)
    assert own["fresh"] is True
    assert own["bid"] == 100
    nxt, _ = state.close_second(5)
    assert nxt["bid"] == 140
    empty, _ = state.close_second(6)
    assert empty["fresh"] is False
    assert empty["bid"] is None


def test_squeeze_waits_for_the_four_hour_close():
    from research.paper_vah import hours_due
    quiet = hours_due("2026-12-10 08:00:00+00:00", datetime(2026, 12, 10, 10, 11, tzinfo=UTC), 4)
    assert quiet == []
    due = hours_due("2026-12-10 08:00:00+00:00", datetime(2026, 12, 10, 12, 1, tzinfo=UTC), 4)
    assert [item.hour for item in due] == [12]


def test_level50_gap_waits_for_the_next_snapshot(tmp_path):
    recorder = Recorder(tmp_path)
    snap = {"topic": "orderbook.50.BTCUSDT", "type": "snapshot", "ts": 1,
            "data": {"s": "BTCUSDT", "b": [["100", "1"]], "a": [["101", "1"]], "u": 1}}
    recorder.book(snap, 1.0)
    recorder.book({"topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 2,
                   "data": {"s": "BTCUSDT", "b": [["100", "2"]], "a": [], "u": 2}}, 2.0)
    assert recorder.books["BTCUSDT"]["bids"][100.0] == 2
    recorder.book({"topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 3,
                   "data": {"s": "BTCUSDT", "b": [["100", "9"]], "a": [], "u": 4}}, 3.0)
    assert recorder.books["BTCUSDT"]["ready"] is False
    assert recorder.books["BTCUSDT"]["bids"] == {}
    assert recorder.books["BTCUSDT"]["sequence_gaps"] == 1
    recorder.book({"topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 4,
                   "data": {"s": "BTCUSDT", "b": [["100", "3"]], "a": [], "u": 5}}, 4.0)
    assert recorder.books["BTCUSDT"]["ready"] is False
    recorder.book(snap, 5.0)
    assert recorder.books["BTCUSDT"]["ready"] is True
    assert recorder.books["BTCUSDT"]["bids"][100.0] == 1
    recorder.book({"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 6,
                   "data": {"s": "BTCUSDT", "b": [["100", "1"]], "a": [["101", "1"]], "u": 50}}, 6.0)
    assert recorder.states["BTCUSDT"].bbo[0] == 100
    assert recorder.books["BTCUSDT"]["sequence_gaps"] == 1


def test_bbo_topics_are_separate_from_depth():
    from research.forward_recorder import _topics
    from research.forward_rules import DEPTH_SYMBOLS, UNIVERSE
    market, bbo, depth = _topics()
    assert bbo == [f"orderbook.1.{symbol}" for symbol in UNIVERSE]
    assert depth == [f"orderbook.50.{symbol}" for symbol in DEPTH_SYMBOLS]
    assert all(not item.startswith("orderbook.") for item in market)
    assert len(DEPTH_SYMBOLS) == 10
    assert len(UNIVERSE) == 40


def test_repeated_level1_snapshot_confirms_the_book(tmp_path):
    recorder = Recorder(tmp_path)
    first = {"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 1000,
             "data": {"s": "BTCUSDT", "b": [["100", "1"]], "a": [["101", "1"]], "u": 50}}
    recorder.book(first, 1.0)
    recorder.book({"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 4000,
                   "data": {"s": "BTCUSDT", "b": [["100", "2"]], "a": [["101", "2"]], "u": 50}}, 4.0)
    assert recorder.bbo_same_update["BTCUSDT"] == 1
    assert recorder.duplicates == 0
    assert recorder.books["BTCUSDT"]["sequence_gaps"] == 0
    own, _ = recorder.states["BTCUSDT"].close_second(1)
    assert own["bid"] == 100
    again, _ = recorder.states["BTCUSDT"].close_second(4)
    assert again["fresh"] is True
    assert again["bid_size"] == 2
    recorder.book({"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 5000,
                   "data": {"s": "BTCUSDT", "b": [["90", "1"]], "a": [["91", "1"]], "u": 40}}, 5.0)
    missed, _ = recorder.states["BTCUSDT"].close_second(5)
    assert missed["bid"] is None
    recorder.book({"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 6000,
                   "data": {"s": "BTCUSDT", "b": [["110", "1"]], "a": [["111", "1"]], "u": 1}}, 6.0)
    restarted, _ = recorder.states["BTCUSDT"].close_second(6)
    assert restarted["bid"] == 110


def test_mark_quote_same_update_is_not_a_trade(tmp_path):
    from research.mark_quotes import apply_mark, open_symbols
    paper = tmp_path / "paper" / "squeeze"
    paper.mkdir(parents=True)
    (paper / "state.json").write_text(json.dumps({
        "open": [{"symbol": "ARIAUSDT", "direction": -1, "entry_price": 1, "notional": 50}],
    }), encoding="utf-8")
    assert open_symbols(tmp_path) == ["ARIAUSDT"]
    book = {}
    message = {"type": "snapshot", "ts": 10, "data": {"s": "ARIAUSDT", "b": [["1", "2"]], "a": [["1.1", "2"]], "u": 7}}
    assert apply_mark(book, message, 10.0) == "apply"
    assert apply_mark(book, message, 14.0) == "same"
    assert book["same_update"] == 1
    assert book["received_ms"] == 14000
    assert apply_mark(book, {"data": {"s": "ARIAUSDT", "b": [["0.5", "1"]], "a": [["0.6", "1"]], "u": 3}}, 15.0) == "ignore"
    assert book["bid"] == 1.0


def test_open_book_splits_balance_mark_and_liquidation(tmp_path):
    from research.forward_report import _entry_ms
    folder = tmp_path / "paper" / "vah"
    folder.mkdir(parents=True)
    trade = {"symbol": "BTCUSDT", "entry_price": 100, "direction": 1, "notional": 50,
             "entry_time": "2026-12-10 02:00:00+00:00"}
    (folder / "state.json").write_text(json.dumps({"equity": 1000, "peak": 1000, "open": [trade]}), encoding="utf-8")
    (folder / "trades.csv").write_text("notional,funding,pnl\n", encoding="utf-8")
    now = 1_796_901_000_000
    quotes = {"BTCUSDT": {"bid": 109, "ask": 111, "received_ms": now - 100}}
    key = f"BTCUSDT:{_entry_ms(trade)}"
    books = paper_section(tmp_path, {}, quotes=quotes, now_ms=now, funding_sums={key: 0.001})
    book = books["vah"]
    assert book["realized_balance"] == 1000
    assert abs(book["unrealized_pnl"] - 5) < 1e-9
    assert book["accrued_funding"] == -0.05
    assert book["estimated_exit_fees"] == 0.0275
    assert book["mark_to_market_equity"] == 1004.895
    assert book["estimated_liquidation_value"] == 1004.395
    stale = {"BTCUSDT": {"bid": 109, "ask": 111, "received_ms": now - 4000}}
    blind = paper_section(tmp_path, {}, quotes=stale, now_ms=now, funding_sums={key: 0.001})
    assert blind["vah"]["mark_to_market_equity"] is None
    assert blind["vah"]["estimated_liquidation_value"] is None


def test_clock_offset_parses_a_fast_host():
    from research.clock_check import parse_tracking
    sample = "\n".join([
        "System time     : 0.120000000 seconds fast of NTP time",
        "Last offset     : -0.010000000 seconds",
        "RMS offset      : 0.013000000 seconds",
        "Root delay      : 0.146000000 seconds",
        "Leap status     : Normal",
    ])
    parsed = parse_tracking(sample)
    assert parsed["system_fast_ms"] == 120
    assert parsed["root_delay_ms"] == 146


def test_quality_window_blocks_evaluation_after_the_original_sample():
    from research.forward_rules import QUALITY_WINDOW_START, evaluation_block_reasons, quality_window_end
    started = 1796046182
    almost = quality_window_end() - 1
    assert "quality_window" in evaluation_block_reasons(started, almost, 300, "book_imbalance", quality_ok=True)
    done = evaluation_block_reasons(started, quality_window_end(), 300, "book_imbalance", quality_ok=False)
    assert done == ["quality"]
    assert evaluation_block_reasons(started, quality_window_end(), 300, "liquidation_cascade", quality_ok=True) == ["sample"]
    assert QUALITY_WINDOW_START == 1796899089


def test_horizon_reports_stay_separate_and_wait(tmp_path):
    from research.quality_horizon import register_window, write_if_due
    folder = tmp_path / "forward" / "quality"
    folder.mkdir(parents=True)
    (folder / "hourly-2026-12-10-iteration-24.2.json").write_text(json.dumps({
        "period": "iteration-24.2",
        "hourly": {"BTCUSDT": {"1": {"seconds": 10, "fresh": 10, "liq": 2, "liq_fresh": 2}}},
    }), encoding="utf-8")
    (folder / "hourly-2026-12-10-iteration-24.3.json").write_text(json.dumps({
        "period": "iteration-24.3",
        "hourly": {"BTCUSDT": {"1": {"seconds": 4, "fresh": 3, "jump": 1, "jump_fresh": 0}}},
    }), encoding="utf-8")
    (folder / "hourly-2026-12-10.json").write_text("{}", encoding="utf-8")
    assert write_if_due(tmp_path, 1796899089 + 23 * 3600) == []
    written = write_if_due(tmp_path, 1796899089 + 24 * 3600)
    assert [path.name for path in written] == ["quality-24h.md"]
    text = written[0].read_text(encoding="utf-8")
    assert "iteration-24.2" in text
    assert "iteration-24.3" in text
    assert "не складываются" in text
    assert write_if_due(tmp_path, 1796899089 + 24 * 3600) == []
    window = json.loads(register_window(tmp_path).read_text(encoding="utf-8"))
    assert window["datasets_merged"] is False
    assert window["hypothesis_clock"] == 1796046182
