"""Offline load of the forward second path. The live collector is not contacted."""

from research.forward_load import probe


def test_second_cost_does_not_grow_with_liquidation_history():
    view = probe()
    assert view["incremental_sums"] is False
    assert view["sum_48h_ms"] < 1.0
    assert view["sum_48h_ms"] < view["sum_1h_ms"] * 3 + 0.25
    assert view["sum_25h_ms"] < 1.0
    assert view["close_40x30_ms"] < 2000
    assert view["spike_ms"] < 20
    gzip = view["gzip"]
    assert gzip["last_ms"] < gzip["first_ms"] * 8 + 5
    assert view["queue_puts_ms"] < 250
    assert view["expire_through"] < view["flush_through"]
    assert view["flush_through"] - view["expire_through"] <= 31
