import pandas as pd

from research.explore_reset import DEV_END, HOLDOUT_START, decide, development_index


def test_development_slice_drops_validation_and_holdout():
    index = pd.DatetimeIndex([
        "2022-12-31",
        "2023-01-01",
        "2024-06-01",
        "2025-05-05",
        "2025-05-06",
        "2026-02-15",
    ], tz="UTC")
    kept = development_index(index)
    assert kept.min() == pd.Timestamp("2023-01-01", tz="UTC")
    assert kept.max() < DEV_END
    assert kept.max() < HOLDOUT_START
    assert pd.Timestamp("2025-05-06", tz="UTC") not in kept


def test_a_losing_screen_is_not_flipped_into_a_candidate():
    screen = {"sharpe": -0.4, "annualized": -0.2, "max_drawdown": -0.1, "rebalances": 40, "stress_return": -1}
    confirm = {"sharpe": 1.2, "annualized": 0.3, "max_drawdown": -0.1, "rebalances": 40, "stress_return": 1}
    decision = decide(screen, confirm, concentration_ok=True)
    assert decision["candidate"] is False
    assert decision["stopped_on_screen"] is True
    assert decision["confirmed_profit"] is False


def test_both_halves_must_clear_the_bar_and_leverage_stays_one():
    screen = {"sharpe": 0.2, "annualized": 0.05, "max_drawdown": -0.1, "rebalances": 40, "stress_return": 1}
    confirm = {"sharpe": 0.6, "annualized": 0.16, "max_drawdown": -0.2, "rebalances": 40, "stress_return": 0.1}
    passed = decide(screen, confirm, concentration_ok=True)
    assert passed["candidate"] is True
    assert passed["leverage"] == 1
    assert passed["confirmed_profit"] is False
    shallow = dict(confirm)
    shallow["annualized"] = 0.14
    assert decide(screen, shallow, concentration_ok=True)["candidate"] is False
    deep = dict(confirm)
    deep["max_drawdown"] = -0.26
    assert decide(screen, deep, concentration_ok=True)["candidate"] is False
    assert decide(screen, confirm, concentration_ok=False)["candidate"] is False
