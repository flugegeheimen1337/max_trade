import json
import zipfile
from datetime import date
from pathlib import Path

import pytest

from core.preflight import evaluate
from research.futures_config import render_futures_config
from research.results import load_strategy_result, summarise
from research.universe import Instrument, classify, select_first_wave
from research.windows import split_windows

ROOT = Path(__file__).resolve().parents[1]
FILTERS = {
    "min_avg_daily_turnover_usdt": 20e6,
    "min_listing_age_days": 180,
    "min_open_interest_usdt": 20e6,
    "max_spread_bps": 5.0,
    "high_volatility_annualized": 1.0,
}


def instrument(**overrides):
    values = {
        "base": "SOL", "tier": "LIQUID", "symbol": "SOL/USDT:USDT", "listed": True,
        "status": "Trading", "listing_age_days": 900, "avg_daily_turnover_usdt": 500e6,
        "open_interest_usdt": 300e6, "spread_bps": 0.5, "annualized_volatility": 0.6,
    }
    values.update(overrides)
    return Instrument(**values)


def render(**overrides):
    base = json.loads((ROOT / "configs" / "config.futures-research.json").read_text())
    kwargs = {
        "exchange": "bybit", "pairs": ["BTC/USDT:USDT"], "timeframe": "15m", "leverage": 5.0,
        "notional_per_trade": 100.0, "price_stop": 0.04, "fee": 0.00055,
        "max_open_trades": 5, "wallet": 1000.0,
    }
    kwargs.update(overrides)
    return render_futures_config(base, **kwargs)


def test_classify_blocks_thin_and_unlisted_contracts():
    assert classify(instrument(listed=False), FILTERS).category == "BLOCKED"
    assert classify(instrument(avg_daily_turnover_usdt=5e6), FILTERS).category == "BLOCKED"
    assert classify(instrument(listing_age_days=30), FILTERS).category == "BLOCKED"
    assert classify(instrument(delivery_time="1767225600000"), FILTERS).category == "BLOCKED"


def test_classify_separates_research_only_and_volatile_contracts():
    assert classify(instrument(spread_bps=7.0), FILTERS).category == "RESEARCH_ONLY"
    assert classify(instrument(open_interest_usdt=1e6), FILTERS).category == "RESEARCH_ONLY"
    assert classify(instrument(annualized_volatility=1.4), FILTERS).category == "HIGH_VOLATILITY"
    assert classify(instrument(tier="CORE", annualized_volatility=1.4), FILTERS).category == "CORE"
    assert classify(instrument(), FILTERS).category == "LIQUID"


def test_first_wave_ranks_eligible_contracts_by_turnover():
    items = [
        classify(instrument(symbol="A", avg_daily_turnover_usdt=30e6), FILTERS),
        classify(instrument(symbol="B", avg_daily_turnover_usdt=90e6), FILTERS),
        classify(instrument(symbol="C", spread_bps=9.0), FILTERS),
    ]
    assert [item.symbol for item in select_first_wave(items, 5)] == ["B", "A"]


def test_rendered_config_keeps_notional_and_price_stop_across_leverage():
    config = render(leverage=5.0)
    assert config["dry_run"] is True
    assert config["margin_mode"] == "isolated"
    assert config["stake_amount"] == pytest.approx(20.0)
    assert config["stoploss"] == pytest.approx(-0.2)
    assert "api_server" not in config
    assert evaluate(config, "", "futures_research") == []


def test_rendered_config_rejects_unsafe_leverage():
    with pytest.raises(ValueError):
        render(leverage=20.0)
    with pytest.raises(ValueError):
        render(leverage=10.0, price_stop=0.12)


def test_futures_preflight_rejects_live_and_cross_margin():
    config = render()
    config["dry_run"] = False
    assert evaluate(config, "", "futures_research")
    config = render()
    config["margin_mode"] = "cross"
    assert evaluate(config, "", "futures_research")
    config = render()
    config["exchange"]["secret"] = "x"
    assert evaluate(config, "", "futures_research")


def test_split_windows_are_contiguous_and_ordered():
    windows = split_windows(date(2023, 1, 1), date(2025, 1, 1), {
        "development": 0.6, "validation": 0.2, "holdout": 0.2,
    })
    dev, val, hold = (windows[key].split("-") for key in ("development", "validation", "holdout"))
    assert dev[0] == "20230101" and hold[1] == "20250101"
    assert dev[1] == val[0] and val[1] == hold[0]


def test_engulfing_counts_an_open_equal_to_the_previous_close():
    import pandas as pd

    from research.event_study import patterns

    df = pd.DataFrame({
        "open": [10.0, 10.0, 9.0], "close": [10.0, 9.0, 10.5],
        "high": [10.2, 10.1, 10.6], "low": [9.8, 8.9, 8.9], "volume": [1.0, 1.0, 1.0],
    })
    mask, direction = patterns(df)["bull_engulfing"]
    assert direction == 1
    assert mask.tolist() == [False, False, True]


def test_pit_universe_uses_only_turnover_before_the_month():
    import pandas as pd

    from research.pit_universe import build

    days = pd.date_range("2024-01-01", "2024-02-29", freq="D", tz="UTC")
    early = pd.Series(100.0, index=days)
    late = pd.Series([1.0 if day < pd.Timestamp("2024-02-01", tz="UTC") else 1000.0 for day in days],
                     index=days)
    old = pd.Timestamp("2020-01-01", tz="UTC")
    months = [pd.Timestamp("2024-02-01", tz="UTC"), pd.Timestamp("2024-03-01", tz="UTC")]
    result = build({"A": early, "B": late}, {"A": old, "B": old}, months,
                   top=1, min_age_days=180, min_turnover=0.0)
    assert result == {"2024-02": ["A"], "2024-03": ["B"]}


def test_pit_universe_skips_young_contracts():
    import pandas as pd

    from research.pit_universe import build

    days = pd.date_range("2024-01-01", "2024-01-31", freq="D", tz="UTC")
    young = pd.Timestamp("2023-12-01", tz="UTC")
    result = build({"A": pd.Series(1e9, index=days)}, {"A": young},
                   [pd.Timestamp("2024-02-01", tz="UTC")], top=5, min_age_days=180, min_turnover=0.0)
    assert result == {"2024-02": []}


def test_open_interest_is_used_one_hour_after_its_timestamp(tmp_path):
    import pandas as pd

    from research.market_data import open_interest

    start = pd.Timestamp("2024-01-01", tz="UTC")
    (tmp_path / "BTC-1h.csv").write_text(
        "timestamp,open_interest_contracts\n"
        f"{int(start.timestamp() * 1000)},10\n"
        f"{int((start + pd.Timedelta(hours=1)).timestamp() * 1000)},20\n"
    )
    candles = pd.DataFrame({"date": pd.date_range(start, periods=3, freq="h", tz="UTC")})
    values = open_interest(candles, tmp_path, "BTC/USDT:USDT").tolist()
    assert pd.isna(values[0])
    assert values[1:] == [10, 20]


def test_parameter_grid_is_a_full_product_with_stable_labels():
    from scripts.futures import params_label, parse_grid

    grid = parse_grid(["channel=24,48", "oi_threshold=0,0.03"])
    assert len(grid) == 4
    assert {"channel": 48.0, "oi_threshold": 0.03} in grid
    assert params_label({"oi_threshold": 0.03, "channel": 48.0}) == "-channel48-oi_threshold0.03"
    assert parse_grid([]) == [{}]


def test_summarise_splits_long_short_and_counts_costs(tmp_path):
    trades = [
        {"pair": "BTC/USDT:USDT", "is_short": False, "profit_abs": 10.0, "amount": 1.0,
         "open_rate": 100.0, "close_rate": 110.0, "fee_open": 0.001, "fee_close": 0.001,
         "funding_fees": -0.5, "exit_reason": "exit_signal", "enter_tag": "L",
         "close_date": "2024-01-05 00:00:00+00:00"},
        {"pair": "ETH/USDT:USDT", "is_short": True, "profit_abs": -4.0, "amount": 1.0,
         "open_rate": 100.0, "close_rate": 104.0, "fee_open": 0.001, "fee_close": 0.001,
         "funding_fees": 0.2, "exit_reason": "liquidation", "enter_tag": "S",
         "close_date": "2024-02-05 00:00:00+00:00"},
    ]
    archive = tmp_path / "backtest-result-1.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("backtest-result-1.json", json.dumps({"strategy": {"X": {"trades": trades}}}))
        handle.writestr("backtest-result-1_config.json", "{}")
    name, result = load_strategy_result(archive)
    summary = summarise(result, 1000.0)
    assert name == "X"
    assert summary["trades"] == 2
    assert summary["net_profit_abs"] == pytest.approx(6.0)
    assert summary["profit_factor"] == pytest.approx(2.5)
    assert summary["long"]["trades"] == 1 and summary["short"]["trades"] == 1
    assert summary["fees_abs"] == pytest.approx(0.414)
    assert summary["funding_abs"] == pytest.approx(-0.3)
    assert summary["liquidations"] == 1
    assert summary["worst_month"] == pytest.approx(-0.004)


def test_signal_events_do_not_overlap_within_the_horizon():
    import numpy as np

    from research.signal_scan import non_overlapping

    kept = non_overlapping(np.array([0, 1, 3, 4, 8, 9]), 4)
    assert kept.tolist() == [0, 4, 8]


def test_benjamini_hochberg_keeps_only_strong_pvalues():
    import numpy as np

    from research.signal_scan import bh_reject

    pvalues = np.array([0.001, 0.008, 0.039, 0.041, 0.6])
    assert bh_reject(pvalues, 0.05).tolist() == [True, True, False, False, False]


def test_midnight_funding_belongs_to_the_previous_day():
    import pandas as pd

    from research.portfolio import funding_by_day

    dates = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00", "2024-01-02 00:00", "2024-01-02 08:00"], utc=True)
    daily = funding_by_day(pd.DataFrame({"date": dates, "funding_rate": [0.1, 0.2, 0.3, 0.4]}))
    assert daily.iloc[0] == pytest.approx(0.6)
    assert daily.iloc[1] == pytest.approx(0.4)


def test_portfolio_weights_apply_next_day_and_shorts_receive_funding():
    import pandas as pd

    from research.portfolio import portfolio_returns

    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    closes = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=index)
    funding = pd.DataFrame({"A": [0.0, 0.001, 0.002]}, index=index)
    weights = pd.DataFrame({"A": [-1.0, -1.0, 0.0]}, index=index)
    daily = portfolio_returns(weights, closes, funding, fee=0.001)
    assert daily["gross"].tolist() == pytest.approx([0.0, -0.1 + 0.001, 0.1 + 0.002])
    assert daily["cost"].tolist() == pytest.approx([0.0, 0.001, 0.0])


def test_carry_earns_basis_change_and_funding_and_pays_both_legs():
    import pandas as pd

    from research.portfolio import carry_returns

    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    spot = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=index)
    perp = pd.DataFrame({"A": [100.0, 102.0, 102.0]}, index=index)
    funding = pd.DataFrame({"A": [0.0, 0.001, 0.001]}, index=index)
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5]}, index=index)
    daily = carry_returns(weights, spot, perp, funding, fee=0.00055, spot_fee=0.001)
    assert daily["gross"].tolist() == pytest.approx([0.0, 0.5 * (0.01 - 0.02 + 0.001), 0.5 * (1 / 101 + 0.001)])
    assert daily["cost"].tolist() == pytest.approx([0.0, 0.5 * 0.00155, 0.0])


class FakeBybit:
    """Serves hourly klines newest first, at most `limit` per call, like the v5 API."""

    def __init__(self, timestamps):
        self.timestamps = sorted(timestamps)
        self.calls = 0

    def publicGetV5MarketKline(self, params):
        self.calls += 1
        inside = [t for t in self.timestamps if params["start"] <= t <= params["end"]]
        page = sorted(inside, reverse=True)[: params["limit"]]
        return {"result": {"list": [[str(t), "1", "2", "0.5", "1.5", "10", "15"] for t in page]}}


def test_kline_pages_cover_the_whole_range_without_duplicates(monkeypatch):
    from research import bybit_history

    monkeypatch.setattr(bybit_history, "KLINE_PAGE", 4)
    hour = bybit_history.HOUR_MS
    fake = FakeBybit([i * hour for i in range(10)])
    df = bybit_history.klines(fake, "XUSDT", "60", 0, 9 * hour, hour)
    assert len(df) == 10
    assert df["date"].is_monotonic_increasing
    assert fake.calls == 3


def test_resample_and_names_follow_freqtrade_layout():
    import pandas as pd

    from research.bybit_history import file_stem, pair_of, resample

    dates = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    hourly = pd.DataFrame({"date": dates, "open": range(8), "high": range(1, 9), "low": range(8),
                           "close": range(1, 9), "volume": [1.0] * 8})
    four = resample(hourly, "4h")
    assert four["open"].tolist() == [0, 4]
    assert four["close"].tolist() == [4, 8]
    assert four["volume"].tolist() == [4.0, 4.0]
    assert pair_of("1000PEPEUSDT") == "1000PEPE/USDT:USDT"
    assert file_stem("LUNAUSDT") == "LUNA_USDT_USDT"


def test_signal_short_is_flat_when_every_member_is_flagged():
    import pandas as pd

    from research.portfolio import signal_short_weights

    index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    closes = pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, 1.0], "C": [1.0, 1.0]}, index=index)
    eligible = closes.notna()
    flags = pd.DataFrame({"A": [True, True], "B": [False, True], "C": [False, True]}, index=index)
    weights = signal_short_weights(flags, eligible, closes, neutral=True)
    assert weights.iloc[0].tolist() == pytest.approx([-0.5, 0.25, 0.25])
    assert weights.iloc[1].abs().sum() == 0
    short_only = signal_short_weights(flags, eligible, closes, neutral=False)
    assert short_only.iloc[1].tolist() == pytest.approx([-1 / 3] * 3)


def test_value_area_grows_from_the_point_of_control():
    import numpy as np

    from research.signal_scan import value_area

    poc, low, high = value_area(np.array([1.0, 2.0, 10.0, 5.0, 1.0, 1.0]))
    assert (poc, low, high) == (2, 2, 3)
    poc, low, high = value_area(np.array([0.0, 0.0, 5.0, 0.0, 0.0]))
    assert (poc, low, high) == (2, 2, 2)


def test_grid_earns_on_oscillation_and_loses_below_its_range():
    import pandas as pd

    from research.grid import run_month

    dates = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    swing = pd.DataFrame({"date": dates, "open": 100.0, "high": 106.0, "low": 94.0, "close": 100.0})
    earned = run_month(swing, pd.Series(dtype=float), 90.0, 110.0, 10, maker=0.0, taker=0.0)
    assert earned.sum() > 0
    falling = pd.DataFrame({"date": dates, "open": 100.0, "high": 100.0, "low": 80.0, "close": 80.0})
    lost = run_month(falling, pd.Series(dtype=float), 90.0, 110.0, 10, maker=0.0, taker=0.0)
    assert lost.sum() < 0


def test_leverage_compounds_and_stops_at_ruin():
    import pandas as pd

    from research.portfolio import leverage_stats

    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    net = pd.Series([0.1, -0.25, 0.1], index=index)
    assert leverage_stats(net, 1)["final"] == pytest.approx(1.1 * 0.75 * 1.1 - 1)
    ruined = leverage_stats(net, 5)
    assert ruined["final"] == -1.0
    assert ruined["ruin_day"] == "2024-01-02"


def test_event_trades_skip_overlaps_and_charge_inner_funding_only():
    import numpy as np
    import pandas as pd

    from research.events import FEE, make_trades

    dates = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": np.arange(100.0, 110.0), "close": np.arange(100.5, 110.5)})
    rates = pd.Series([0.001, 0.002, 0.004], index=dates[[2, 3, 5]])
    trades = make_trades(df, np.array([2, 3, 5]), 3, -1, rates, "X")
    assert list(trades["entry"]) == [dates[2], dates[5]]
    first = trades.iloc[0]
    assert first["net"] == pytest.approx(-(105 / 102 - 1) + 0.002 - 2 * FEE)
    tail = make_trades(df, np.array([8]), 3, 1, None, "X")
    assert tail.iloc[0]["net"] == pytest.approx(109.5 / 108 - 1 - 2 * FEE)
    assert tail.iloc[0]["exit"] == dates[-1] + pd.Timedelta(hours=1)


def test_sizing_liquidates_the_margin_and_respects_free_capital():
    import pandas as pd

    from research.events import FEE
    from research.sizing import simulate

    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    trades = pd.DataFrame({"entry": [t0, t0 + pd.Timedelta(hours=1)], "exit": [t0 + pd.Timedelta(days=1)] * 2,
                           "move": [0.05, 0.05], "worst": [-0.2, -0.01], "pair": ["A", "B"]})
    liquidated = simulate(trades.iloc[:1], 0.1, 10)
    assert liquidated["liquidations"] == 1
    assert liquidated["final"] == pytest.approx(1000 - 100 - 1000 * FEE)
    calm = simulate(trades.iloc[:1], 0.1, 2)
    assert calm["final"] == pytest.approx(1000 + 200 * (0.05 - 2 * FEE))
    full = simulate(trades, 1.0, 1)
    assert full["trades"] == 1 and full["skipped"] == 1


def test_paper_catchup_fills_missed_bars_without_repeating_the_last():
    from datetime import UTC, datetime

    from research.paper_levels import RULES, hours_due as level_hours
    from research.paper_vah import hours_due

    now = datetime(2026, 11, 29, 12, 29, tzinfo=UTC)
    due = hours_due("2026-11-28 23:00:00+00:00", now, 1)
    assert [str(hour) for hour in (due[0], due[-1])] == [
        "2026-11-29 00:00:00+00:00", "2026-11-29 12:00:00+00:00"]
    assert len(due) == 13
    assert [str(hour) for hour in hours_due("2026-11-28 20:00:00+00:00", now, 4)] == [
        "2026-11-29 00:00:00+00:00", "2026-11-29 04:00:00+00:00",
        "2026-11-29 08:00:00+00:00", "2026-11-29 12:00:00+00:00"]
    assert hours_due("2026-11-29 12:00:00+00:00", now, 1) == []

    class Book:
        def __init__(self, last):
            self.state = {"last_hour": last}

    books = {name: Book("2026-11-28 23:00:00+00:00" if RULES[name][2] == 1 else "2026-11-28 20:00:00+00:00")
             for name in RULES}
    caught = level_hours(books, now)
    assert str(caught[0]) == "2026-11-29 00:00:00+00:00"
    assert str(caught[-1]) == "2026-11-29 12:00:00+00:00"
    assert len(caught) == 13


def test_scheme_limit_fills_only_when_the_next_bar_reaches_the_close():
    import numpy as np
    import pandas as pd

    from research.book_recorder import summarise
    from research.schemes import book_returns, funding_ok, limit_filled, scheme_trades

    assert limit_filled(1, 100.0, 99.0, 101.0)
    assert not limit_filled(1, 100.0, 100.1, 102.0)
    assert limit_filled(-1, 100.0, 99.0, 100.0)
    assert not limit_filled(-1, 100.0, 98.0, 99.9)
    assert funding_ok(1, -0.0001, "aligned")
    assert funding_ok(1, 0.0, "aligned")
    assert not funding_ok(1, 0.0001, "aligned")
    assert not funding_ok(1, float("nan"), "aligned")
    assert funding_ok(-1, 0.0001, "aligned")
    assert not funding_ok(-1, -0.0001, "aligned")

    dates = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "date": dates,
        "open": [100.0, 101.0, 101.0, 101.0, 101.0, 101.0],
        "high": [101.0, 102.0, 102.0, 102.0, 102.0, 102.0],
        "low": [99.0, 100.5, 100.0, 100.0, 100.0, 100.0],
        "close": [100.0, 101.0, 101.0, 101.0, 101.0, 101.0],
    })
    mask = np.array([True, False, False, False, False, False])
    assert scheme_trades(frame, mask, 2, 1, pd.Series(dtype=float), "maker", "any").empty
    taken = scheme_trades(frame, mask, 2, 1, pd.Series(dtype=float), "taker", "any")
    assert len(taken) == 1
    assert taken["net"].iloc[0] == pytest.approx(-0.0011)

    touched = frame.copy()
    touched.loc[1, "low"] = 100.0
    filled = scheme_trades(touched, mask, 2, 1, pd.Series(dtype=float), "maker", "any")
    assert len(filled) == 1
    assert filled["net"].iloc[0] == pytest.approx(101.0 / 100.0 - 1 - 0.00075)

    rows = [
        {"ts": 0, "s": "BTC", "mid": 100.0, "bid": 3.0, "ask": 1.0},
        {"ts": 300_000, "s": "BTC", "mid": 101.0, "bid": 1.0, "ask": 1.0},
    ]
    assert book_returns(rows, 300_000) == pytest.approx([0.01])
    book = {"b": [["99", "1"], ["98", "1"]], "a": [["101", "1"], ["102", "1"]]}
    assert summarise(book)["spread_bps"] == pytest.approx(200.0)


def test_imbalance_uses_only_a_confirmed_pivot_and_an_open_gap():
    import pandas as pd

    from research.imbalance import events_for

    dates = pd.date_range("2024-01-01", periods=40, freq="h", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    df.loc[8, ["low", "close"]] = [90.0, 95.0]
    df.loc[20, ["low", "close"]] = [89.0, 100.0]
    swept = events_for(df)["sweep"]
    assert any(bar == 20 and direction == 1 and stop == 89.0 for bar, direction, stop in swept)
    assert all(bar >= 14 for bar, _, _ in swept)

    gap = df.copy()
    gap.loc[30, ["open", "high", "low", "close"]] = [100.0, 110.0, 100.0, 109.0]
    gap.loc[31, ["open", "high", "low", "close"]] = [112.0, 113.0, 111.0, 112.0]
    gap.loc[32, ["open", "high", "low", "close"]] = [112.0, 114.0, 105.0, 113.0]
    found = events_for(gap)["fvg"]
    assert any(bar == 32 and direction == 1 and stop == 101.0 for bar, direction, stop in found)


def test_level_signal_fires_only_on_the_last_closed_bar():
    import pandas as pd

    from research.paper_levels import fits, resolve_trade, signal_now

    dates = pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    df.loc[20, "high"] = 110.0
    df.loc[40, "high"] = 110.1
    broken = df.copy()
    broken.loc[79, "close"] = 112.0
    fired = signal_now(broken, "break")
    assert fired is not None and fired[0] == 1 and fired[1] < 110.1
    assert signal_now(df, "break") is None
    assert not fits(1000, 9_500, 600)
    assert fits(1000, 9_500, 500)

    bars = pd.DataFrame({"date": dates[:4], "open": [100.0, 100.0, 100.5, 101.0],
                         "high": [100.0, 101.0, 103.0, 101.0], "low": [100.0, 99.5, 98.0, 101.0]})
    assert resolve_trade(bars.iloc[:2], dates[1], 1, 99.0, 102.0, 48, pd.Timedelta(hours=1)) is None
    exit_time, price = resolve_trade(bars, dates[1], 1, 99.0, 102.0, 48, pd.Timedelta(hours=1))
    assert price == 99.0 and exit_time == dates[2] + pd.Timedelta(hours=1)
    timed = resolve_trade(bars.iloc[:3], dates[0], 1, 50.0, 150.0, 3, pd.Timedelta(hours=1),
                          (dates[3], 101.0))
    assert timed == (dates[3], 101.0)


def test_bracket_counts_the_stop_when_a_bar_touches_both():
    import numpy as np
    import pandas as pd

    from research.events import FEE
    from research.intraday import bracket_trades

    dates = pd.date_range("2024-01-01", periods=6, freq="5min", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": [100.0, 100.0, 100.5, 101.0, 101.0, 101.0],
                       "high": [100.0, 101.0, 103.0, 101.0, 101.0, 101.0],
                       "low": [100.0, 99.5, 98.0, 101.0, 101.0, 101.0], "close": 100.0})
    bar = pd.Timedelta(minutes=5)
    both = bracket_trades(df, np.array([1]), np.array([1.0]), np.array([1.0]), None, "X", bar)
    assert both.iloc[0]["net"] == pytest.approx(99 / 100 - 1 - 2 * FEE)
    assert both.iloc[0]["exit"] == dates[2] + bar
    short = bracket_trades(df, np.array([1]), np.array([-1.0]), np.array([0.25]), None, "X", bar)
    assert short.iloc[0]["net"] == pytest.approx(-(100.25 / 100 - 1) - 2 * FEE)


def test_intraday_levels_ignore_the_current_bar_and_day():
    import pandas as pd

    from research.intraday import levels

    dates = pd.date_range("2024-01-01", periods=600, freq="5min", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    spiked = df.copy()
    spiked.loc[400, "high"] = 500.0
    for kind in ("donchian", "prev_day"):
        upper, _ = levels(df, kind, 12)
        upper_spiked, _ = levels(spiked, kind, 12)
        assert upper[400] == upper_spiked[400] or (pd.isna(upper[400]) and pd.isna(upper_spiked[400]))
    _, prev_low = levels(df, "prev_day", 12)
    assert pd.isna(prev_low[100]) and prev_low[300] == 99.0


def test_analog_neighbours_and_patterns_use_only_the_past():
    import numpy as np
    import pandas as pd

    from research.analog import features, nearest

    library = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0], [0.1, 0.0]], dtype=np.float32)
    picked = nearest(library, np.array([[0.0, 0.05]], dtype=np.float32), 2)
    assert set(picked[0]) == {0, 3}
    dates = pd.date_range("2024-01-01", periods=800, freq="h", tz="UTC")
    prices = pd.Series(np.exp(np.sin(np.arange(800) / 7.0) * 0.05) * 100)
    df = pd.DataFrame({"date": dates, "open": prices, "close": prices})
    base = features(df, 3, 2)
    changed = df.copy()
    changed.loc[790:, ["open", "close"]] *= 3
    after = features(changed, 3, 2)
    row = base.index[base["date"] == dates[780]][0]
    assert np.allclose(base.loc[row, ["x0", "x1", "x2", "vol"]], after.loc[row, ["x0", "x1", "x2", "vol"]])
    assert base.loc[row, "outcome"] == pytest.approx(df["open"][783] / df["open"][781] - 1)


def test_paper_signal_needs_a_wick_above_vah_and_closes_below_it():
    import pandas as pd

    from research.paper_vah import rejected_vah

    bars = pd.DataFrame({"high": [99.0, 103.0], "close": [98.0, 99.5]})
    assert rejected_vah(bars, 100.0)
    assert not rejected_vah(bars.assign(close=[101.0, 99.5]), 100.0)
    assert not rejected_vah(bars.assign(high=[99.0, 99.9]), 100.0)


def test_paper_levels_use_only_bars_before_the_day():
    import pandas as pd

    from research import paper_vah

    dates = pd.date_range("2024-01-01", periods=paper_vah.PROFILE_HOURS + 24, freq="h", tz="UTC")
    hourly = pd.DataFrame({"date": dates, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    day = dates[paper_vah.PROFILE_HOURS]
    before = paper_vah.levels_before(hourly, day)
    spiked = hourly.copy()
    spiked.loc[spiked["date"] >= day, ["high", "close", "volume"]] = [500.0, 500.0, 1e6]
    assert paper_vah.levels_before(spiked, day) == before
    assert paper_vah.levels_before(hourly, dates[10]) is None


def test_weekly_hold_and_universe_of_the_holding_day():
    import pandas as pd

    from research.portfolio import hold_every, universe_mask

    index = pd.date_range("2024-01-29", periods=10, freq="D", tz="UTC")
    weights = pd.DataFrame({"A": range(10)}, index=index, dtype=float)
    held = hold_every(weights, 7, index[0])
    assert held["A"].tolist() == [0, 0, 0, 0, 0, 0, 0, 7, 7, 7]
    mask = universe_mask(index, pd.Index(["A", "B"]), {"2024-01": ["A"], "2024-02": ["B"]})
    assert mask.loc[index[1], "A"] and not mask.loc[index[1], "B"]
    assert mask.loc[index[2], "B"] and not mask.loc[index[2], "A"]


def test_percent_stop_is_one_percent_and_a_smaller_stake_loses_less_margin():
    import numpy as np
    import pandas as pd

    from research.pace import account, build_trades

    dates = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame({
        "date": dates,
        "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "high": [101.0, 101.0, 101.0, 101.0, 101.0, 101.0],
        "low": [99.0, 99.0, 98.0, 99.0, 99.0, 99.0],
        "close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
    })
    trades = build_trades(df, np.array([1]), np.array([1.0]), np.array([1.0]), pd.Series(dtype=float),
                          "BTC/USDT:USDT", pd.Timedelta(hours=1), tp_frac=0.01, sl_frac=0.01)
    assert trades.iloc[0]["move"] == pytest.approx(-0.01)
    assert trades.iloc[0]["risk"] == pytest.approx(0.01)
    crash = pd.DataFrame([{"entry": dates[0], "exit": dates[1], "move": -0.20, "risk": 0.01,
                           "net": -0.20, "pair": "BTC"}])
    small = account(crash, dates[0], dates[0] + pd.Timedelta(days=2), None, margin=0.01)
    assert small["liquidations"] == 1
    assert small["final"] == pytest.approx(1000 - 10 - 100 * 0.00055)


def test_pace_book_caps_the_day_and_liquidates_past_the_stop():
    import pandas as pd

    from research.pace import LIQUIDATION, account, signal_frames

    dates = pd.date_range("2024-01-01", periods=140, freq="h", tz="UTC")
    df = pd.DataFrame({"date": dates, "open": 100.0, "high": 110.0, "low": 90.0, "close": 100.0, "volume": 1.0})
    df.loc[100:119, ["high", "low"]] = [101.0, 99.0]
    df.loc[120, ["open", "high", "low", "close"]] = [100.0, 112.0, 100.0, 108.0]
    found = signal_frames(df)["range"]
    assert any(bar == 120 and direction == 1 for bar, direction, _ in zip(*found))

    day = pd.Timestamp("2024-06-01", tz="UTC")
    rows = [{"entry": day + pd.Timedelta(minutes=i), "exit": day + pd.Timedelta(minutes=i + 1),
             "move": 0.01, "risk": 0.01, "net": 0.01 - 0.0011, "pair": f"P{i:03d}"} for i in range(60)]
    rows.append({"entry": day + pd.Timedelta(days=1), "exit": day + pd.Timedelta(days=1, hours=1),
                 "move": -0.20, "risk": 0.01, "net": -0.20, "pair": "CRASH"})
    trades = pd.DataFrame(rows)
    end = day + pd.Timedelta(days=3)
    capped = account(trades, day, end, 50)
    assert capped["trades"] == 51
    assert capped["liquidations"] == 1
    wiped = account(trades.iloc[-1:], day, end, None)
    assert wiped["liquidations"] == 1
    assert wiped["final"] == pytest.approx(1000 - 50 - 500 * 0.00055)
    assert LIQUIDATION < 0.10
