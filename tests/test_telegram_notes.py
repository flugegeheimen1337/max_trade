"""Formatting, authorization, dedup, and missing data for the Telegram notes."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from research.telegram_notes import (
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
    assert "Требует внимания" in text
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
    assert "connection_repeat" in kinds
    close = next(item["text"] for item in first if item["kind"] == "paper_vah")
    assert "A&amp;B" in close
    assert "+2.50" in close
    assert "1003.70" in close
    saved = json.loads(json.dumps(state))
    again = plan_alerts(saved, obs)
    assert again == []
    obs["collectors"] = {"forward": {"up": False, "age_s": None}}
    down = plan_alerts(saved, obs)
    assert any(item["kind"] == "collector_down" for item in down)
    obs["collectors"] = {"forward": {"up": True, "age_s": 2.0}}
    up = plan_alerts(saved, obs)
    assert any("данные снова идут" in item["text"] for item in up)
    low = dict(obs)
    low["disk_free_gb"] = 40
    low["ram_gb"] = 0.5
    warned = plan_alerts(saved, low)
    assert any(item["text"].startswith("Свободный диск") for item in warned)
    assert any(item["text"].startswith("Доступная память") for item in warned)
    assert plan_alerts(saved, low) == []
