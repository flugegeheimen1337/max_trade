import numpy as np
import pandas as pd

from research.explore_mechanisms import (
    T_MIN,
    judge,
    residual_momentum_weights,
    stress_low_beta_weights,
)


def _prices(rows: int = 220, names: int = 12, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2023-01-01", periods=rows, freq="D", tz="UTC")
    market = rng.normal(0, 0.01, rows).cumsum()
    data = {"BTC/USDT:USDT": 100 * np.exp(market)}
    for i in range(names):
        idiosyncratic = rng.normal(0, 0.01, rows).cumsum()
        data[f"C{i}/USDT:USDT"] = 10 * np.exp(0.8 * market + idiosyncratic)
    return pd.DataFrame(data, index=index)


def test_a_later_price_does_not_change_an_earlier_residual_weight():
    close = _prices()
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    before, _, _ = residual_momentum_weights(close, eligible)
    bumped = close.copy()
    bumped.iloc[-1] = bumped.iloc[-1] * 1.5
    after, _, _ = residual_momentum_weights(bumped, eligible)
    pd.testing.assert_frame_equal(before.iloc[:-2], after.iloc[:-2])


def test_today_return_does_not_trigger_today_stress_book():
    close = _prices(seed=5)
    calm, calm_stress = stress_low_beta_weights(close)
    shocked = close.copy()
    shocked.iloc[-1, 0] = shocked.iloc[-2, 0] * 1.4
    moved, stress = stress_low_beta_weights(shocked)
    pd.testing.assert_frame_equal(calm, moved)
    pd.testing.assert_series_equal(calm_stress, stress)


def test_multiplicity_and_lucky_days_block_a_pass_without_flipping_a_loss():
    screen = {"sharpe": 0.2, "annualized": 0.05, "max_drawdown": -0.1, "rebalances": 40, "stress_return": 1, "t": 0.2}
    confirm = {"sharpe": 0.8, "annualized": 0.2, "max_drawdown": -0.1, "rebalances": 40, "stress_return": 1, "t": 1.0, "top_coin_share": 0.2}
    weak = judge(screen, confirm, concentration_ok=True, robust=confirm, extra_ok=True, extra_reason="unused")
    assert weak["candidate"] is False
    assert weak["reason"] == "multiple_testing"
    assert weak["t_min"] == T_MIN
    strong = dict(confirm)
    strong["t"] = 3
    fragile = dict(confirm)
    fragile["annualized"] = 0.01
    fragile["t"] = 0.2
    lucky = judge(screen, strong, concentration_ok=True, robust=fragile, extra_ok=True, extra_reason="unused")
    assert lucky["reason"] == "few_lucky_days"
    lost = dict(screen)
    lost["sharpe"] = -0.2
    stopped = judge(lost, strong, concentration_ok=True, robust=strong, extra_ok=True, extra_reason="unused")
    assert stopped["stopped_on_screen"] is True
    assert stopped["candidate"] is False
