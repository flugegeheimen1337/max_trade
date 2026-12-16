import json
from datetime import UTC, datetime

from research.coverage_gap import annotate_host_off, describe_uncovered, note_resume, overlap_seconds
from research.forward_io import TradeIndex
from research.forward_recorder import Recorder
from research.forward_rules import QUALITY_WINDOW_START
from research.jsonl_recover import decode_line, recover_tail, scan_jsonl
from research.lab_keep import ensure_services, restart_plan
from research.quality_horizon import render_horizon

LAST_MS = 1796960892908
NULS = 2258


def _day() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _trade(trade_id: str, received: int = LAST_MS) -> bytes:
    return (json.dumps({"id": trade_id, "s": "BTCUSDT", "received": received}) + "\n").encode()


def test_nul_tail_is_unicode_error_and_not_a_json_error():
    raw = b"\x00" * NULS
    try:
        json.loads(raw)
    except UnicodeDecodeError as error:
        assert "utf-32" in str(error)
        assert error.start == 2256
    else:
        raise AssertionError("2258 NULs must raise UnicodeDecodeError")
    kind, item, detail = decode_line(raw)
    assert kind == "incomplete"
    assert item is None
    assert detail == "no newline"
    kind, item, _detail = decode_line(b"\x00" * 64)
    assert kind == "incomplete"
    assert item is None


def test_torn_nul_tail_is_saved_then_removed_and_ids_stay_unique(tmp_path):
    path = tmp_path / "trades" / f"{_day()}.jsonl"
    path.parent.mkdir()
    path.write_bytes(_trade("keep") + b"\x00" * NULS)
    path.with_name(path.stem + ".off").write_text("0", encoding="utf-8")
    recorder = Recorder(tmp_path)
    assert path.read_bytes() == _trade("keep")
    saved = path.with_name(path.name + ".torn")
    assert saved.read_bytes() == b"\x00" * NULS
    meta = json.loads(path.with_name(saved.name + ".json").read_text(encoding="utf-8"))
    assert meta["bytes"] == NULS
    message = {"topic": "publicTrade.BTCUSDT", "data": [
        {"s": "BTCUSDT", "S": "Buy", "v": "1", "p": "100", "T": 1000, "i": "keep"}]}
    recorder.market(message, 2.0)
    assert recorder.duplicates == 1
    assert path.read_text(encoding="utf-8").count("keep") == 1
    again = Recorder(tmp_path)
    again.market(message, 3.0)
    assert again.duplicates == 1
    count = again._index.conn.execute("SELECT COUNT(*) FROM ids").fetchone()[0]
    assert count == 1


def test_incomplete_last_line_is_not_indexed(tmp_path):
    path = tmp_path / "day.jsonl"
    path.write_bytes(_trade("whole") + b'{"id":"par')
    report = recover_tail(path)
    assert report["torn"] is True
    assert path.read_bytes() == _trade("whole")
    assert path.with_name(path.name + ".torn").read_bytes() == b'{"id":"par'
    seen = []

    def on_line(kind, item, detail, start, raw):
        seen.append(item.get("id") if item else kind)

    assert scan_jsonl(path, 0, on_line) == path.stat().st_size
    assert seen == ["whole"]


def test_damaged_complete_lines_are_quarantined_and_neighbors_kept(tmp_path, capsys):
    day = _day()
    path = tmp_path / "trades" / f"{day}.jsonl"
    path.parent.mkdir()
    path.write_bytes(
        _trade("before")
        + b'{"id":"bad\n'
        + b'{"id":"\xc3"}\n'
        + _trade("after")
    )
    recorder = Recorder(tmp_path)
    text = capsys.readouterr().out
    assert "quarantine" in text
    assert recorder.quarantined == 2
    quarantine = path.with_name(path.name + ".quarantine").read_bytes()
    assert b"invalid" in quarantine
    assert b"undecodable" in quarantine
    assert b'{"id":"bad\n' in path.read_bytes()
    assert b'{"id":"\xc3"}\n' in path.read_bytes()
    ids = {row[0] for row in recorder._index.conn.execute("SELECT id FROM ids")}
    assert ids == {"before", "after"}
    assert "bad" not in ids


def test_bloom_false_positive_still_inserts_once(tmp_path):
    index = TradeIndex(tmp_path, "2026-12-11")
    index.bloom.add("ghost")
    index.remember_existing("ghost")
    index.remember_existing("ghost")
    index.commit()
    assert index.conn.execute("SELECT COUNT(*) FROM ids").fetchone()[0] == 1
    index.remember_existing("ghost")
    index.commit()
    assert index.conn.execute("SELECT COUNT(*) FROM ids").fetchone()[0] == 1
    index.close()


def test_host_off_does_not_fill_pending_or_count_as_fresh(tmp_path):
    day = _day()
    folder = tmp_path / "trades"
    folder.mkdir()
    path = folder / f"{day}.jsonl"
    path.write_bytes(_trade("live") + b"\x00" * NULS)
    (tmp_path / "status.json").write_text(json.dumps({
        "asof": LAST_MS // 1000 - 11,
        "started": 1796046182,
    }), encoding="utf-8")
    quality = tmp_path / "quality"
    quality.mkdir()
    from research.forward_recorder import PERIOD
    (quality / f"hourly-{day}-{PERIOD}.json").write_text(json.dumps({
        "period": PERIOD,
        "hourly": {"BTCUSDT": {"499155": {
            "seconds": 1944, "fresh": 1241, "trade": 1339, "liq": 31, "depth": 1944,
            "liq_fresh": 18, "trade_fresh": 1038, "spike": 1078, "spike_fresh": 812,
            "jump": 61, "jump_fresh": 61,
        }}},
    }), encoding="utf-8")
    recorder = Recorder(tmp_path)
    assert recorder.last_closed == LAST_MS // 1000
    gap = json.loads((tmp_path / "uncovered.json").read_text(encoding="utf-8"))
    assert gap["last_record_received_ms"] == LAST_MS
    assert gap["covered"] is False
    assert gap["counts_as_fresh"] is False
    assert gap["filled"] is False
    assert gap["resume_received_ms"] is None
    recorder.pending.append({
        "hypothesis": "book_imbalance", "symbol": "BTCUSDT", "signal_second": LAST_MS // 1000 - 30,
        "direction": 1, "ref_second": LAST_MS // 1000 - 29, "due_second": LAST_MS // 1000 + 20,
        "extra": {}, "ref_bid": 100.0, "ref_ask": 100.1,
    })
    recorder.states["BTCUSDT"].on_bbo(130, 130.1, 1, 1, received_ms=LAST_MS + 5_000_000)
    recorder.expire(recorder.last_closed + 1, recorder.last_closed + 1000)
    recorder.drain()
    outcome = json.loads((tmp_path / "outcomes" / f"{day}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert outcome["gap"] is True
    assert outcome["out_bid"] is None
    assert outcome["gap_reason"] == "late"
    assert recorder.hourly["BTCUSDT"][499155]["fresh"] == 1241
    assert recorder.hourly["BTCUSDT"][499155]["seconds"] == 1944
    recorder._note_cover("BTCUSDT", 499160 * 3600, {"fresh": True, "depth": True})
    recorder._write_coverage()
    stored = json.loads((quality / f"hourly-{day}-{PERIOD}.json").read_text(encoding="utf-8"))
    assert stored["hourly"]["BTCUSDT"]["499155"]["fresh"] == 1241
    assert stored["hourly"]["BTCUSDT"]["499160"]["fresh"] == 1
    assert "499156" not in stored["hourly"]["BTCUSDT"]
    recorder.market({"topic": "tickers.BTCUSDT", "data": {"symbol": "BTCUSDT"}}, (LAST_MS + 6_000_000) / 1000)
    closed = json.loads((tmp_path / "uncovered.json").read_text(encoding="utf-8"))
    assert closed["resume_received_ms"] == LAST_MS + 6_000_000
    assert closed["counts_as_fresh"] is False
    assert closed["duration_s"] == 6000.0


def test_restart_plan_pauses_after_three_failures_and_resets_when_present():
    state = {}
    action, state, warn = restart_plan(state, True, 1_000)
    assert (action, warn, state["consecutive"]) == ("start", False, 1)
    action, state, warn = restart_plan(state, True, 1_060)
    assert (action, warn, state["consecutive"]) == ("start", False, 2)
    action, state, warn = restart_plan(state, True, 1_120)
    assert action == "start"
    assert warn is True
    assert state["pause_until"] == 1_120 + 1800
    assert state["consecutive"] == 0
    action, state, warn = restart_plan(state, True, 1_121)
    assert action == "skip"
    assert warn is False
    action, state, warn = restart_plan(state, False, 1_122)
    assert state == {"consecutive": 0, "pause_until": 0}
    action, state, warn = restart_plan(state, True, 2_000)
    assert action == "start"
    assert state["consecutive"] == 1


def test_keeper_does_not_start_a_present_service_and_alerts_on_the_brake(tmp_path, monkeypatch):
    commands = [
        '["python3","-m","research.paper_vah","vah"]',
        '["python3","-m","research.paper_vah","squeeze"]',
        '["python3","-m","research.paper_levels"]',
        '["python3","-m","research.tape_recorder"]',
        '["python3","-m","research.book_recorder"]',
        '["python3","-m","research.forward_recorder"]',
        '["python3","-m","research.mark_quotes"]',
    ]
    monkeypatch.setattr("research.lab_keep.running_commands", lambda: commands)
    calls = []
    monkeypatch.setattr("research.lab_keep.subprocess.call", lambda *args, **kwargs: calls.append(args))
    assert ensure_services(tmp_path, now=1_000) == []
    assert calls == []
    monkeypatch.setattr("research.lab_keep.running_commands", lambda: [
        item for item in commands if "forward_recorder" not in item
    ])
    ensure_services(tmp_path, now=1_060)
    ensure_services(tmp_path, now=1_120)
    ensure_services(tmp_path, now=1_180)
    alerts = (tmp_path / "user_data" / "research" / "forward" / "alerts.jsonl").read_text(encoding="utf-8")
    assert "Прямой коллектор Bybit" in alerts
    assert "30 минут" in alerts
    calls.clear()
    started = ensure_services(tmp_path, now=1_181)
    assert "forward" not in started
    assert calls == []


def test_quality_windows_count_the_gap_as_uncovered(tmp_path):
    start = LAST_MS / 1000
    resume = LAST_MS + 6_000_000
    end = resume / 1000
    day = 86400
    assert overlap_seconds(start, end, QUALITY_WINDOW_START, QUALITY_WINDOW_START + day) == 6000
    assert overlap_seconds(start, end, QUALITY_WINDOW_START, QUALITY_WINDOW_START + 2 * day) == 6000
    assert overlap_seconds(start, end, QUALITY_WINDOW_START, QUALITY_WINDOW_START + 14 * day) == 6000
    path = tmp_path / "forward" / "uncovered.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "last_record_received_ms": LAST_MS,
        "last_record_iso": "2026-12-11T07:48:12.908+04:00",
        "resume_received_ms": resume,
        "resume_iso": "2026-12-11T09:28:12.908+04:00",
        "duration_s": 6000,
        "covered": False,
        "counts_as_fresh": False,
        "filled": False,
    }), encoding="utf-8")
    boot_ms = 1796967486000
    annotate_host_off(
        path,
        "2026-12-11T07:48:12.908+04:00",
        "2026-12-11T09:38:06.000+04:00",
        LAST_MS,
        boot_ms,
    )
    text = render_horizon(tmp_path, 24, int(end))
    assert "не входит в свежие" in text
    assert "6000" in text
    assert "Выключение машины" in text
    assert "не наблюдение качества" in text
    described = describe_uncovered(json.loads(path.read_text(encoding="utf-8")), int(end))
    assert any("Пересечение с окном 24 ч: 6000.000 с" in line for line in described)
    assert any("Пересечение с окном 48 ч: 6000.000 с" in line for line in described)
    assert any("Пересечение с окном 14 суток: 6000.000 с" in line for line in described)
    closed = note_resume(path, resume)
    assert closed["resume_received_ms"] == resume


def test_a_late_clock_closes_the_second_that_owns_the_quote():
    from research.forward_rules import SymbolState, seconds_to_close
    state = SymbolState("BTCUSDT", False)
    state.on_bbo(100, 100.1, 1, 1, received_ms=1_000_100)
    state.on_bbo(101, 101.1, 1, 1, received_ms=1_010_100)
    row, _signals = state.close_second(1000)
    assert row["fresh"] is True
    assert row["bid"] == 100
    expire_through, flush_through = seconds_to_close(100, 107)
    assert (expire_through, flush_through) == (100, 106)
    expire_through, flush_through = seconds_to_close(100, 150)
    assert expire_through == 119
    assert flush_through == 149


def test_a_late_close_does_not_use_a_later_message():
    from research.forward_rules import SymbolState
    state = SymbolState("BTCUSDT", True)
    state.on_bbo(100, 100.1, 1, 1, received_ms=3_100, exchange_ms=5_100, match_ms=3_040)
    state.on_depth((1.0, 1.0, 2.0, 2.0), received_ms=3_200)
    state.on_trade("Buy", 10, received_ms=3_400)
    state.on_ticker(100, 100, 5, 0.0001, 9, received_ms=3_500)
    state.on_bbo(140, 140.1, 1, 1, received_ms=5_100, exchange_ms=5_050, match_ms=5_040)
    state.on_depth((9.0, 9.0, 9.0, 9.0), received_ms=5_200)
    state.on_trade("Sell", 80, received_ms=5_300)
    state.on_ticker(140, 140, 8, 0.0002, 11, received_ms=5_400)
    early, _ = state.close_second(3, sealed_ms=8_000)
    assert early["bid"] == 100
    assert early["fresh"] is True
    assert early["age_ms"] == 900
    assert early["recv_ms"] == 3_100
    assert early["ex_ms"] == 5_100
    assert early["match_ms"] == 3_040
    assert early["sealed_ms"] == 8_000
    assert early["bid10"] == 1.0
    assert early["mark"] == 100
    later, _signals = state.close_second(5, sealed_ms=8_100)
    assert later["bid"] == 140
    assert later["bid10"] == 9.0
    assert later["mark"] == 140
    assert later["recv_ms"] == 5_100
    points = list(state.trade_points)
    assert (3, 10) in points
    assert (5, 80) in points


def test_new_quality_window_does_not_write_before_its_hour(tmp_path):
    from research.forward_rules import QUALITY_WINDOW_2_START
    from research.quality_horizon import prospective_outlook, write_prospective_if_due
    assert write_prospective_if_due(tmp_path, QUALITY_WINDOW_2_START + 3599) == []
    view = prospective_outlook(tmp_path, QUALITY_WINDOW_2_START + 10)
    assert view["old_window_passes"] is False
    assert view["reachable"] is True
    assert view["btc_fresh"] == 0
    assert view["symbols"] == []


def test_new_window_keeps_btc_gate_and_lists_other_symbols(tmp_path):
    import json
    from research.forward_rules import QUALITY_FRESH_SHARE, QUALITY_WINDOW_2_START
    from research.quality_horizon import prospective_outlook, render_prospective
    hour = QUALITY_WINDOW_2_START // 3600
    folder = tmp_path / "forward" / "quality"
    folder.mkdir(parents=True)
    payload = {
        "period": "iteration-24.5",
        "hourly": {
            "BTCUSDT": {str(hour): {"seconds": 100, "fresh": 100}},
            "QUSDT": {str(hour): {"seconds": 100, "fresh": 30}},
        },
    }
    (folder / "hourly-2026-12-15-iteration-24.5.json").write_text(json.dumps(payload), encoding="utf-8")
    view = prospective_outlook(tmp_path, QUALITY_WINDOW_2_START + 100)
    assert view["btc_fresh"] == 100
    assert view["fresh_share"] == 1
    assert view["reachable"] is True
    by_name = {row["symbol"]: row for row in view["symbols"]}
    assert by_name["QUSDT"]["fresh"] == 30
    assert by_name["QUSDT"]["share"] < QUALITY_FRESH_SHARE
    assert view["symbols_below_95"] == ["QUSDT"]
    text = render_prospective(tmp_path, 1, QUALITY_WINDOW_2_START + 3600)
    assert "QUSDT" in text
    assert "несопоставимы" in text or "не складываются" in text
    assert "Ориентир не переносится" in text
    assert "Бюджет несвежих" in text
    assert view["unfresh_seconds"] == 0
    assert view["unfresh_budget"] > 0


def test_liquidation_window_reads_the_tail_not_the_whole_day():
    from collections import deque
    from research.forward_rules import SymbolState
    state = SymbolState("BTCUSDT", False)
    state.liq_side_seconds = deque((second, 1.0, 2.0) for second in range(1, 20_001))
    state.liq_seconds = deque((second, 3.0) for second in range(1, 20_001))
    buy, sell = state._liq_sides(20_000, 300)
    assert (buy, sell) == (300.0, 600.0)
    assert state._liq_sum(20_000, 60) == 180.0


def test_a_live_quote_is_not_restarted_and_three_hangs_pause():
    from research.lab_keep import HANG_CONFIRM_SECONDS, HANG_GRACE_SECONDS, HANG_PAUSE_SECONDS, hang_plan, quote_condition
    assert quote_condition({"t": 1000, "bid": 1, "ask": 2}, 1010) == "receiving"
    assert quote_condition({"t": 1000, "bid": None, "ask": None}, 1030) == "no_quotes"
    assert quote_condition({"t": 1000, "bid": 1, "ask": 2}, 1040) == "behind"
    assert quote_condition({"t": 1000, "bid": 1, "ask": 2}, 1200) == "not_writing"
    assert quote_condition(None, 1000) == "no_sample"
    action, state, notice = hang_plan({}, "no_quotes", 0)
    assert action == "wait" and notice is None
    action, state, notice = hang_plan(state, "no_quotes", HANG_CONFIRM_SECONDS)
    assert (action, notice) == ("restart", "start")
    action, during, notice = hang_plan(state, "no_quotes", HANG_CONFIRM_SECONDS + HANG_GRACE_SECONDS - 1)
    assert action == "skip"
    restarted = HANG_CONFIRM_SECONDS
    notices = ["start"]
    for expected in ("start", "exhausted"):
        restarted += HANG_GRACE_SECONDS
        action, state, notice = hang_plan(state, "no_quotes", restarted)
        assert (action, notice) == ("restart", expected)
        notices.append(notice)
    assert notices == ["start", "start", "exhausted"]
    action, state, notice = hang_plan(state, "no_quotes", restarted + HANG_GRACE_SECONDS)
    assert action == "skip"
    assert state["pause_until"] == restarted + HANG_PAUSE_SECONDS
    action, cleared, notice = hang_plan(state, "receiving", restarted + HANG_GRACE_SECONDS)
    assert notice == "recovered"
    assert cleared["consecutive"] == 0
    assert cleared["pause_until"] == 0


def test_census_decision_stays_on_the_first_row(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from research.catalog_census import census_origin
    from research.telegram_notes import stage_lines
    path = tmp_path / "forward" / "quality" / "ms300-catalog-census.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"t": 100, "unique_ends": 1}\n{"t": 90000, "unique_ends": 2}\n', encoding="utf-8")
    assert census_origin(tmp_path)["t"] == 100
    origin = datetime(2026, 12, 15, 13, 44, tzinfo=ZoneInfo("Asia/Dubai")).timestamp()
    text = "\n".join(stage_lines({"ms300_census_origin": {"t": origin}, "ms300_census": {"t": origin + 90000}}))
    assert "16 декабря 2026, 13:44" in text
    assert "17 декабря" not in text


def test_watchdog_notifies_once_per_confirmed_fault_and_then_pauses(tmp_path, monkeypatch):
    import json
    from research.lab_keep import HANG_CONFIRM_SECONDS, HANG_GRACE_SECONDS, recover_forward, restart_plan
    research = tmp_path / "user_data" / "research"
    calls = []
    monkeypatch.setattr("research.lab_keep.restart_forward_container", lambda: calls.append("restart") or True)

    monkeypatch.setattr("research.lab_keep.running_commands", lambda: [])
    state = {}
    recover_forward(research, state, 0)
    assert calls == []
    assert restart_plan({}, True, 0)[0] == "start"

    monkeypatch.setattr("research.lab_keep.running_commands", lambda: ["research.forward_recorder"])
    clock = {"t": 10_000, "bid": 1, "ask": 2}
    monkeypatch.setattr("research.lab_keep.last_sealed_quote", lambda path: dict(clock))
    recover_forward(research, state, 10_005)
    assert calls == []

    clock.update(bid=None, ask=None)
    recover_forward(research, state, 10_000)
    assert calls == []
    now = 10_000 + HANG_CONFIRM_SECONDS
    clock["t"] = now
    recover_forward(research, state, now)
    assert calls == ["restart"]
    assert "Начинаю восстановление" in (research / "forward" / "alerts.jsonl").read_text(encoding="utf-8")
    assert state["forward_recoveries"] == 1

    for _ in range(2):
        now += HANG_GRACE_SECONDS
        clock["t"] = now
        recover_forward(research, state, now)
    assert len(calls) == 3
    assert "остановлено после 3 попыток" in (research / "forward" / "alerts.jsonl").read_text(encoding="utf-8")
    stored = json.loads(json.dumps(state))
    now += HANG_GRACE_SECONDS
    clock["t"] = now
    recover_forward(research, stored, now)
    assert len(calls) == 3

    clock.update(t=now, bid=9, ask=10)
    recover_forward(research, stored, now)
    alerts = (research / "forward" / "alerts.jsonl").read_text(encoding="utf-8")
    assert "снова пишет свежую котировку" in alerts
    assert stored["forward_recoveries"] == 3
    assert stored["forward_hang"]["consecutive"] == 0

    behind = {}
    clock.update(t=now - 40, bid=9, ask=10)
    recover_forward(research, behind, now)
    assert len(calls) == 3

    silent = {}
    clock.update(t=now - 180, bid=None, ask=None)
    recover_forward(research, silent, now)
    assert len(calls) == 3
    recover_forward(research, silent, now + HANG_CONFIRM_SECONDS)
    assert len(calls) == 4
    assert silent["forward_recoveries"] == 1

    monkeypatch.setattr("research.lab_keep.last_sealed_quote", lambda path: None)
    before = len(calls)
    recover_forward(research, silent, now + HANG_CONFIRM_SECONDS + 5)
    assert len(calls) == before
