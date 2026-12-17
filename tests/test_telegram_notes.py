"""Formatting, authorization, dedup, and missing data for the Telegram notes."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from research.telegram_notes import (
    CEILING_ROWS,
    SILENCE_SECONDS,
    STALL_SECONDS,
    daily_messages,
    esc,
    money,
    plan_alerts,
    reply_for,
    share,
)

DUBAI = ZoneInfo("Asia/Dubai")


def facts():
    return {
        "now": datetime(2026, 12, 11, 15, 0, tzinfo=DUBAI),
        "paper": {
            "vah": {
                "realized_pnl": -1.239,
                "unrealized_pnl": 0.2,
                "estimated_liquidation_value": 1000.123456,
                "open": 2,
                "closed": 14,
                "stopped": None,
            },
            "squeeze": {
                "realized_pnl": -13.905,
                "unrealized_pnl": None,
                "estimated_liquidation_value": None,
                "open": 6,
                "closed": 28,
                "stopped": None,
            },
            "1h_break_3R": {"realized_pnl": -500.1969, "unrealized_pnl": 41.8, "open": 13, "closed": 283},
            "1h_reject_3R": {"realized_pnl": -1, "unrealized_pnl": 1, "open": 1, "closed": 1},
            "1h_retest_3R": {"realized_pnl": -1, "unrealized_pnl": 1, "open": 1, "closed": 1},
            "4h_break_3R": {"realized_pnl": -1, "unrealized_pnl": 1, "open": 1, "closed": 1},
        },
        "hypotheses": {
            "book_imbalance": {"buckets": 508, "need": 300, "ready_days": 14, "ready": False},
            "liquidation_cascade": {"buckets": 0, "need": 300, "ready_days": 90, "ready": False},
        },
        "polymarket": {
            "protocols": [{
                "protocol_version": "ms-60",
                "effective_sample_size": 19.1088123,
                "valid_observations": 424,
                "ready_to_evaluate": False,
                "by_hypothesis": [{
                    "hypothesis": "MS01",
                    "effective_sample_size": 19.1,
                    "valid_observations": 424,
                    "ready_to_evaluate": False,
                }],
            }],
            "hypotheses": [{
                "hypothesis": "EF01",
                "effective_sample_size": 0.0,
                "valid_observations": 0,
                "ready_to_evaluate": False,
            }],
            "arbitrage": {"after_all_costs": 0},
            "mm02": {"depth_confirmed_executions": 0},
            "bybit_seconds": {"symbols": {"BTCUSDT": {"age_s": 1.17136, "usable_for_horizon_60": True}}},
            "bybit_freshness": {"pct_within_5s": 0.0627, "pct_within_15s": None, "samples": 10},
        },
        "poly_limits": (200, 14),
        "poly_growth": {"ms-60": 12},
        "resources": {"loadavg": ["1.10", "0.99", "1.12"], "mem_available_gb": 11.19, "disk_free_gb": 921.1633},
        "quality_windows": [{"name": "48h", "due": "2026-12-12T14:38:09+04:00", "due_reached": False}],
        "research_started": 1796046182,
        "poly_first_unix": 1796986116,
        "errors": ["Polymarket, закрытия с длительностью: 2 (1013: 2), книг восстановлено 2"],
        "collectors": {"forward": {"up": True, "age_s": 2.0}, "poly-iter10": {"up": False, "age_s": None}},
        "trade_age_s": 2.0,
        "trade_up": True,
        "poly_book_age_s": None,
        "poly_up": False,
        "trade_growth": 1024 ** 2 * 12.5,
        "poly_growth_bytes": None,
        "day_pnl": {"vah": (1.5, 1), "squeeze": (0.0, 1)},
        "prior_close": {},
        "confirmed_profitable": [],
        "snapshot_stale": False,
    }


def test_money_percent_and_html_escape_round_without_inventing_zeros():
    assert money(None) == "нет данных"
    assert money(-1.239) == "-1.24"
    assert share(None) == "нет данных"
    assert share(0.0627) == "6.27%"
    assert esc("A&B <x>") == "A&amp;B &lt;x&gt;"


def test_daily_note_is_compact_and_splits_under_the_telegram_limit():
    parts = daily_messages(facts())
    text = "\n".join(parts)
    assert all(len(part) <= 3800 for part in parts)
    assert "1000.12" in text
    assert "1000.123456" not in text
    assert "equity_full" not in text
    assert "VAH Long" in text
    assert "Compression Short" in text
    assert "Отрицательный контроль" in text
    assert "1h Break" in text
    assert "порог числа да" in text
    assert "число и срок нет" in text
    assert "Оценка закрыта" in text
    assert "60 с, книга (MS01)" in text
    assert "Сводка" in text
    assert text.find("Сводка") < text.find("оценка закрытия")
    assert "Критические неисправности" in text
    assert "Ближайшее решение: 14 декабря 2026, 17:43 Asia/Dubai · 14 суток Max Trade." in text
    assert "MS-60: снимок недоступен" not in text
    assert "MS-60: эфф. выборка 19.11" in text
    assert "Поиск преимущества" in text
    assert "Новых exploratory-книг в снимке нет." in text
    assert "процесс не найден" in text
    assert "не доказанная независимость" in text
    assert "эфф. выборка 19.11" in text
    assert "после комиссий на валидной книге: 0" in text
    assert "подтверждённых виртуальных исполнений: 0" in text
    assert "Подтверждённых прибыльных стратегий: 0" in text
    assert "Незавершённые исследования не оценивались." in text
    assert "нет снимка суточной давности" in text
    assert "сумма не складывается" in text
    assert "закрытия за 24 ч +0.00 (1)" in text
    assert "нереализовано нет данных" in text
    assert "оценка закрытия нет данных" in text
    assert "≤15 с нет данных" in text


def test_missing_snapshot_is_not_rewritten_as_zero():
    empty = daily_messages({"now": datetime(2026, 12, 11, 15, 0, tzinfo=DUBAI), "confirmed_profitable": []})
    text = "\n".join(empty)
    assert "снимок недоступен" in text or "счёт недоступен" in text
    assert "Polymarket: снимок готовности недоступен" in text
    assert "гипотезы Max Trade: снимок недоступен" in text
    assert "после комиссий на валидной книге: нет данных" in text
    assert "0.00" not in text.split("Polymarket")[1].split("Арбитраж")[0]


def test_commands_are_read_only_and_reject_other_chats():
    payload = facts()
    assert reply_for(7, ["42"], "/pnl", payload) is None
    assert reply_for("42", ["42"], "привет", payload) is None
    pnl = "\n".join(reply_for("42", ["42"], "/pnl@LabBot", payload))
    assert "VAH Long" in pnl
    assert "1h Break" in pnl
    assert "/trade" not in pnl or "Гипотезы" not in pnl
    report = "\n".join(reply_for(42, [42], "/report", payload))
    assert "Подтверждённых прибыльных стратегий" in report
    unknown = reply_for("42", ["42"], "/order BTC", payload)
    assert unknown == [
        "Неизвестная команда. Доступны: /status /pnl /trade /poly /research /health /report /errors. "
        "Команды только читают данные."
    ]


def test_dedup_survives_a_restart_and_skips_single_reconnects(tmp_path):
    now = 1_000_000.0
    state = {}
    obs = {
        "now": now,
        "day": "2026-12-11",
        "paper_trades": {"vah": [{"key": "old", "symbol": "BTCUSDT", "direction": "лонг", "pnl": 1.2, "equity": 1001.2}]},
        "stopped": {"vah": None},
        "connection_closes": [{"code": 1013, "t": now - 10, "recovered": True}],
        "collectors": {"forward": {"up": True, "age_s": 1.0}},
        "poly_ready": [],
        "ram_gb": 11.0,
        "disk_free_gb": 900.0,
    }
    assert plan_alerts(state, obs) == []
    obs["paper_trades"]["vah"].append({
        "key": "new", "symbol": "A&B", "direction": "лонг", "pnl": 2.5, "equity": 1003.7,
    })
    obs["connection_closes"] = [{"code": 1013, "t": now - index, "recovered": True} for index in (10, 20, 30)]
    obs["stopped"]["squeeze"] = "drawdown limit"
    first = plan_alerts(state, obs)
    kinds = [item["kind"] for item in first]
    assert "paper_vah" in kinds
    assert "paper_stop" in kinds
    assert "connection_repeat" not in kinds
    assert len(state["reconnect_seen"]) == 3
    close = next(item["text"] for item in first if item["kind"] == "paper_vah")
    assert "A&amp;B" in close
    assert "+2.50" in close
    assert "1003.70" in close
    saved = json.loads(json.dumps(state))
    again = plan_alerts(saved, obs)
    assert again == []
    obs["collectors"] = {"forward": {"up": False, "age_s": None}}
    down = plan_alerts(saved, obs)
    assert any("процесс не найден" in item["text"] for item in down)
    assert plan_alerts(saved, obs) == []
    obs["collectors"] = {"forward": {"up": True, "age_s": 2.0}}
    up = plan_alerts(saved, obs)
    assert any("данные снова идут" in item["text"] for item in up)
    assert plan_alerts(saved, obs) == []
    low = dict(obs)
    low["disk_free_gb"] = 40
    low["ram_gb"] = 0.5
    warned = plan_alerts(saved, low)
    assert any("Свободный диск" in item["text"] for item in warned)
    assert any("Доступная память" in item["text"] for item in warned)
    assert plan_alerts(saved, low) == []


def _progress_obs(now, protocols, **extra):
    progress = {
        "protocols": protocols,
        "missing_instruments": extra.pop("missing", []),
        "bybit_second_age_s": extra.pop("second_age", 1.0),
        "trade_buckets": extra.pop("buckets", {}),
        "trade_ready": extra.pop("ready", []),
    }
    return {
        "now": now,
        "day": "2026-12-15",
        "paper_trades": {},
        "stopped": {},
        "connection_closes": [],
        "collectors": extra.pop("collectors", {"poly-iter10": {"up": True, "age_s": 2.0}, "forward": {"up": True, "age_s": 2.0}}),
        "poly_ready": [],
        "ram_gb": 10.0,
        "disk_free_gb": 900.0,
        "trade_age_s": extra.pop("trade_age", 2.0),
        "progress": progress,
    }


def test_progress_alerts_are_aggregated_and_not_repeated_every_minute():
    state = {}
    protocols = [{
        "protocol": "ms-60",
        "signals": 10,
        "valid": 4,
        "effective": 3.0,
        "events": 2,
        "last_signal": -SILENCE_SECONDS - 1,
    }]
    first = plan_alerts(state, _progress_obs(0.0, protocols))
    assert [item["kind"] for item in first] == []
    later = plan_alerts(state, _progress_obs(STALL_SECONDS, protocols))
    assert later == []
    assert any("коллектор работает" in text for text in state["watch_notes"])
    assert any("не тишина рынка" in text for text in state["watch_notes"])
    assert plan_alerts(state, _progress_obs(STALL_SECONDS + 60, protocols)) == []


def test_valid_rows_can_stall_while_signals_continue():
    state = {}
    view = {
        "protocol": "ms-60",
        "signals": 10,
        "valid": 4,
        "effective": 3.0,
        "events": 2,
        "last_signal": 0.0,
    }
    plan_alerts(state, _progress_obs(0.0, [view]))
    stalled = dict(view, signals=25, last_signal=60.0)
    assert plan_alerts(state, _progress_obs(60.0, [stalled])) == []
    noted = plan_alerts(state, _progress_obs(60.0 + STALL_SECONDS, [dict(stalled, last_signal=60.0 + STALL_SECONDS)]))
    assert noted == []
    assert any("валидные наблюдения не растут" in text for text in state["watch_notes"])


def test_progress_separates_a_ceiling_a_stale_source_and_natural_quiet():
    state = {}
    base = [{
        "protocol": "ms-300",
        "signals": 100,
        "valid": 1000,
        "effective": 9.9,
        "events": 10,
        "last_signal": 0.0,
    }]
    plan_alerts(state, _progress_obs(
        0.0, base, second_age=SILENCE_SECONDS + 5,
        buckets={"book_imbalance": 100}, ready=["book_imbalance"],
    ))
    grown = [dict(base[0], valid=1000 + CEILING_ROWS, signals=160, last_signal=STALL_SECONDS)]
    noted = plan_alerts(state, _progress_obs(
        STALL_SECONDS,
        grown,
        second_age=SILENCE_SECONDS + 5,
        buckets={"book_imbalance": 100},
        ready=["book_imbalance"],
    ))
    assert noted == []
    text = "\n".join(state["watch_notes"])
    assert "потолок" in text
    assert "не сбой" in text
    assert "Источник устарел" in text
    assert "не неисправность" in text
    assert "Дисбаланс стакана" in text


def test_a_down_collector_is_not_called_a_market_silence():
    state = {}
    protocols = [{
        "protocol": "ms-60",
        "signals": 10,
        "valid": 4,
        "effective": 3.0,
        "events": 2,
        "last_signal": 0.0,
    }]
    collectors = {"poly-iter10": {"up": False, "age_s": None}, "forward": {"up": True, "age_s": 2.0}}
    down = plan_alerts(state, _progress_obs(0.0, protocols, collectors=collectors))
    assert any("процесс не найден" in item["text"] for item in down)
    assert all(item.get("phase") != "resolved" for item in down)
    later = plan_alerts(state, _progress_obs(STALL_SECONDS, [dict(protocols[0], last_signal=-SILENCE_SECONDS)], collectors=collectors))
    assert all(item["kind"] != "progress" for item in later)


def test_paper_trades_are_not_listed_as_technical_errors(tmp_path):
    from research.telegram_notes import _day_errors
    path = tmp_path / "forward" / "alerts.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"t": 1797400000, "kind": "paper_squeeze", "text": "Compression Short BTC"}\n'
        '{"t": 1797400001, "kind": "collector_down", "text": "нет свежих данных"}\n',
        encoding="utf-8",
    )
    lines = _day_errors(tmp_path, 1797401000)
    assert any("нет свежих" in line for line in lines)
    assert all("Compression" not in line for line in lines)


def test_previous_ram_reads_the_latest_mark_from_a_generator(tmp_path):
    from research.telegram_notes import _previous_ram
    path = tmp_path / "forward" / "monitor_samples.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"t": 1, "mem_available_gb": 11.0}\n'
        '{"t": 2, "mem_available_gb": null}\n'
        '{"t": 3, "mem_available_gb": 12.1}\n',
        encoding="utf-8",
    )
    assert _previous_ram(tmp_path) == 12.1


def test_collector_uptime_is_the_process_clock_not_the_research_epoch(tmp_path):
    import os
    from research.telegram_notes import process_uptime_s
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "stat").write_text("btime 1000\n", encoding="utf-8")
    pid = proc / "42"
    pid.mkdir()
    (pid / "cmdline").write_bytes(b"python3\x00-m\x00research.forward_recorder\x00")
    ticks = os.sysconf("SC_CLK_TCK")
    # Field 22, starttime, sits 20 tokens after the command closing paren.
    (pid / "stat").write_text(
        "42 (python3) S " + " ".join(["0"] * 18) + f" {50 * ticks}\n",
        encoding="utf-8",
    )
    assert process_uptime_s("research.forward_recorder", 1050, proc) == 0
    assert process_uptime_s("research.forward_recorder", 1100, proc) == 50


def test_an_incident_opens_once_and_worsens_only_when_the_process_is_gone():
    state = {}
    stale = {"now": 1000.0, "collectors": {"poly-iter10": {"up": True, "age_s": 1000}}}
    first = plan_alerts(state, stale)
    assert len(first) == 1
    assert "нет свежих данных" in first[0]["text"]
    assert plan_alerts(state, stale) == []
    missing = {"now": 1060.0, "collectors": {"poly-iter10": {"up": False, "age_s": None}}}
    worse = plan_alerts(state, missing)
    assert len(worse) == 1
    assert worse[0]["phase"] == "intervention"
    assert plan_alerts(state, missing) == []
    restored = plan_alerts(state, {"now": 1120.0, "collectors": {"poly-iter10": {"up": True, "age_s": 1}}})
    assert any("данные снова идут" in item["text"] for item in restored)
    assert plan_alerts(state, {"now": 1180.0, "collectors": {"poly-iter10": {"up": True, "age_s": 1}}}) == []


def test_quality_loss_is_one_incident_and_a_return_closes_it():
    state = {}
    opened = plan_alerts(state, {"now": 10.0, "quality_reachable": False})
    assert len(opened) == 1
    assert "недостижим" in opened[0]["text"]
    assert plan_alerts(state, {"now": 20.0, "quality_reachable": False}) == []
    closed = plan_alerts(state, {"now": 30.0, "quality_reachable": True})
    assert "снова достижим" in closed[0]["text"]
    assert plan_alerts(state, {"now": 40.0, "quality_reachable": True}) == []


def test_presence_keeps_a_day_and_counts_downtime(tmp_path):
    from research.telegram_notes import _presence_summary, record_presence
    for offset, age in ((0, 1), (60, 1), (120, 2000), (180, 1)):
        record_presence(tmp_path, 1_000_000 + offset, {"forward": {"up": True, "age_s": age}})
    summary = _presence_summary(tmp_path, 1_000_180)
    assert summary["collectors"][0]["availability"] == 0.75
    assert summary["downtime_s"] == 60
