"""Pre-registered forward hypotheses. No orders, no profitability score.

The grid is one receipt-second. A signal decided on second S is filled from the
mid of second S+1, never from S or earlier. Thresholds are refreshed once a
minute from samples that exclude the current minute.
"""

from __future__ import annotations

from collections import deque

UNIVERSE = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT", "XRPUSDT", "NEARUSDT", "HYPEUSDT", "ENAUSDT",
    "XAUUSDT", "CLUSDT", "1000PEPEUSDT", "WLDUSDT", "DOGEUSDT", "PUMPFUNUSDT", "STRKUSDT",
    "SUIUSDT", "ADAUSDT", "SNDKUSDT", "ONDOUSDT", "QUSDT", "SANDUSDT", "UNIUSDT", "QNTUSDT",
    "BNBUSDT", "IRYSUSDT", "TIAUSDT", "AAVEUSDT", "LINKUSDT", "AVAXUSDT", "ZROUSDT", "XAGUSDT",
    "XMRUSDT", "TAOUSDT", "ARBUSDT", "LITUSDT", "MSTRUSDT", "INJUSDT", "XAUTUSDT", "LTCUSDT",
    "JCTUSDT",
)
# Level-50 depth stays on the ten names already on the tape until a later protocol.
DEPTH_SYMBOLS = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "SUIUSDT",
    "LINKUSDT", "AVAXUSDT",
)
HORIZONS = {
    "liquidation_cascade": 60,
    "liquidation_exhaustion": 900,
    "book_imbalance": 60,
    "microprice_deviation": 15,
    "spread_recovery": 60,
    "liquidity_recovery": 15,
    "large_trade_impact": 60,
    "oi_liquidation": 900,
}
READY_EVENTS = 300
READY_DAYS = 14
LIQUIDATION_READY_DAYS = 90
LIQUIDATION_HYPOTHESES = ("liquidation_cascade", "liquidation_exhaustion")
BUCKET_SECONDS = 300
QUOTE_MAX_AGE_MS = 3000
# A quote stays in its own receipt-second this long, so a late clock can still
# close that second. A later second never fills an earlier one.
QUOTE_RETAIN_SECONDS = 30
# Written for the later test. This module does not apply it to the live sample.
FUTURE_T_MIN = 3.5
TAKER = 0.00055
STRESS_SIDE = 0.0002
BPS = 10_000


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    weight = pos - lo
    return ordered[lo] * (1 - weight) + ordered[hi] * weight


def microprice(bid: float, ask: float, bid_size: float, ask_size: float) -> float | None:
    total = bid_size + ask_size
    if bid <= 0 or ask <= bid or total <= 0:
        return None
    return (ask * bid_size + bid * ask_size) / total


def apply_levels(book: dict[float, float], updates: list, snapshot: bool) -> dict[float, float]:
    """Apply one order-book message. A zero size deletes the level."""
    if snapshot:
        return {float(price): float(qty) for price, qty in updates if float(qty) > 0}
    for price, qty in updates:
        level = float(price)
        size = float(qty)
        if size == 0:
            book.pop(level, None)
        else:
            book[level] = size
    return book


def depth_notionals(bids: dict[float, float], asks: dict[float, float]) -> tuple[float, float, float, float] | None:
    """USDT within 10bp and 50bp of the mid, on each side."""
    if not bids or not asks:
        return None
    best_bid = max(bids)
    best_ask = min(asks)
    if best_bid <= 0 or best_ask <= best_bid:
        return None
    mid = (best_bid + best_ask) / 2

    def band(levels: dict[float, float], lo: float, hi: float) -> float:
        return sum(price * qty for price, qty in levels.items() if lo <= price <= hi)

    return (
        band(bids, mid * (1 - 0.001), mid),
        band(asks, mid, mid * (1 + 0.001)),
        band(bids, mid * (1 - 0.005), mid),
        band(asks, mid, mid * (1 + 0.005)),
    )


def pressure_sign(buy_notional: float, sell_notional: float) -> float:
    """Positive when short liquidations (Sell) dominate. Buy means a long was liquidated."""
    if buy_notional == sell_notional:
        return 0.0
    return 1.0 if sell_notional > buy_notional else -1.0


class SymbolState:
    def __init__(self, symbol: str, depth: bool) -> None:
        self.symbol = symbol
        self.depth = depth
        self.bbo: tuple[float, float, float, float] | None = None
        self.bbo_fresh = False
        self.bbo_received_ms: int | None = None
        self.bbo_by_second: dict[int, tuple] = {}
        self.depth_by_second: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self.depth_received_ms: int | None = None
        self.trades_by_second: dict[int, list[tuple[str, float]]] = {}
        self.liqs_by_second: dict[int, list[tuple[str, float]]] = {}
        self.ticker_by_second: dict[int, tuple] = {}
        self.next_funding: int | None = None
        self.depth_now: tuple[float, float, float, float] | None = None
        self.depth_fresh = False
        self.mark: float | None = None
        self.index: float | None = None
        self.oi: float | None = None
        self.funding: float | None = None
        self.trades: list[tuple[str, float]] = []
        self.liqs: list[tuple[str, float]] = []
        self.mids: deque[float] = deque(maxlen=4000)
        self.spreads: deque[float] = deque(maxlen=4000)
        self.stale_flags: deque[bool] = deque(maxlen=4000)
        self.liq_seconds: deque[tuple[int, float]] = deque()
        self.liq_samples: deque[float] = deque(maxlen=1440)
        self.liq_samples_300: deque[float] = deque(maxlen=1440)
        self.liq_p99_300: float | None = None
        self.liq_side_seconds: deque[tuple[int, float, float]] = deque()
        self.oi_samples: deque[float] = deque(maxlen=1440)
        self.oi_points: deque[tuple[int, float]] = deque()
        self.trade_points: deque[tuple[int, float]] = deque()
        self.liq_p99: float | None = None
        self.trade_p99: float | None = None
        self.oi_p99: float | None = None
        self.spread_med: float | None = None
        self.threshold_minute: int | None = None
        self.suppress: dict[str, int] = {}
        self.seconds = 0
        self.fresh_bbo_seconds = 0
        self.invalid_sides = 0

    def on_bbo(self, bid: float, ask: float, bid_size: float, ask_size: float, received_ms: int | None = None,
               exchange_ms: int | None = None, match_ms: int | None = None) -> None:
        if bid > 0 and ask > bid and bid_size >= 0 and ask_size >= 0:
            self.bbo = (bid, ask, bid_size, ask_size)
            self.bbo_fresh = True
            if received_ms is not None:
                received_ms = int(received_ms)
                self.bbo_received_ms = received_ms
                second = received_ms // 1000
                self.bbo_by_second[second] = (
                    bid, ask, bid_size, ask_size, received_ms, exchange_ms, match_ms,
                )
                self._drop_old(self.bbo_by_second, second)

    def on_depth(self, notionals: tuple[float, float, float, float] | None, received_ms: int | None = None) -> None:
        if received_ms is None:
            self.depth_now = notionals
            self.depth_fresh = notionals is not None
            self.depth_received_ms = None
            return
        if notionals is None:
            return
        received_ms = int(received_ms)
        second = received_ms // 1000
        self.depth_by_second[second] = (notionals, received_ms)
        self._drop_old(self.depth_by_second, second)
        self.depth_now = notionals
        self.depth_received_ms = received_ms
        self.depth_fresh = True

    def on_ticker(self, mark, index, oi, funding, next_funding=None, received_ms: int | None = None) -> None:
        if mark is not None:
            self.mark = float(mark)
        if index is not None:
            self.index = float(index)
        if oi is not None:
            self.oi = float(oi)
        if funding is not None:
            self.funding = float(funding)
        if next_funding is not None:
            self.next_funding = int(float(next_funding))
        if received_ms is not None:
            received_ms = int(received_ms)
            second = received_ms // 1000
            self.ticker_by_second[second] = (
                received_ms, self.mark, self.index, self.oi, self.funding, self.next_funding,
            )
            self._drop_old(self.ticker_by_second, second)

    def on_trade(self, side: str, notional: float, received_ms: int | None = None) -> None:
        if side not in ("Buy", "Sell") or notional <= 0:
            self.invalid_sides += 1
            return
        self._keep_print(self.trades, self.trades_by_second, (side, notional), received_ms)

    def on_liquidation(self, side: str, notional: float, received_ms: int | None = None) -> None:
        if side not in ("Buy", "Sell") or notional <= 0:
            self.invalid_sides += 1
            return
        self._keep_print(self.liqs, self.liqs_by_second, (side, notional), received_ms)

    def close_second(self, second: int, sealed_ms: int | None = None) -> tuple[dict, list[dict]]:
        self._thresholds(second)
        bid = ask = bid_size = ask_size = None
        mid = micro = spread = None
        received_ms = exchange_ms = match_ms = None
        saved = self.bbo_by_second.pop(second, None)
        if saved is not None:
            bid, ask, bid_size, ask_size, received_ms = saved[:5]
            if len(saved) > 5:
                exchange_ms = saved[5]
            if len(saved) > 6:
                match_ms = saved[6]
            age = (second + 1) * 1000 - received_ms
            fresh = 0 <= age <= QUOTE_MAX_AGE_MS
        elif self.bbo_received_ms is None and self.bbo_fresh and self.bbo is not None:
            bid, ask, bid_size, ask_size = self.bbo
            age = None
            fresh = True
        else:
            # No quote arrived in this second. A later quote stays in its own second.
            age = None
            fresh = False
        if bid is not None and ask is not None and fresh:
            mid = (bid + ask) / 2
            micro = microprice(bid, ask, bid_size, ask_size)
            spread = (ask - bid) / mid * BPS
        else:
            bid = ask = bid_size = ask_size = None
            fresh = False
        self.trades = self._take_prints(self.trades, self.trades_by_second, second)
        self.liqs = self._take_prints(self.liqs, self.liqs_by_second, second)
        depth = self._depth_known_by(second)
        mark, index, oi, funding, next_funding = self._ticker_known_by(second)
        previous = self.mids[-1] if self.mids else None
        move = abs(mid / previous - 1) if previous and mid else None
        had_trade = bool(self.trades)
        trade_notional = sum(size for _, size in self.trades)
        had_liq = bool(self.liqs)
        had_depth = depth is not None
        signals = self._signals(second, mid, micro, spread, depth, fresh)
        self._remember(second, mid, spread, fresh, oi)
        row = {
            "s": self.symbol, "t": second, "fresh": fresh,
            "bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size,
            "mid": mid, "micro": micro, "spread_bps": spread,
            "bid10": None if depth is None else depth[0],
            "ask10": None if depth is None else depth[1],
            "bid50": None if depth is None else depth[2],
            "ask50": None if depth is None else depth[3],
            "mark": mark, "index": index, "oi": oi, "funding": funding,
            "next_funding": next_funding, "age_ms": age,
            "recv_ms": received_ms, "ex_ms": exchange_ms, "match_ms": match_ms,
            "sealed_ms": sealed_ms,
        }
        self.trades = []
        self.liqs = []
        if self.bbo_received_ms is None or self.bbo_received_ms // 1000 <= second:
            self.bbo_fresh = False
        if not self.depth_by_second:
            self.depth_fresh = False
        self.seconds += 1
        if fresh:
            self.fresh_bbo_seconds += 1
        self.last_cover = {
            "fresh": bool(fresh), "trade": had_trade, "liq": had_liq,
            "depth": had_depth, "move": move, "trade_notional": trade_notional,
            "spike": self.trade_p99 is not None and trade_notional > self.trade_p99,
        }
        return row, signals

    def _thresholds(self, second: int) -> None:
        minute = second // 60
        if minute == self.threshold_minute:
            return
        self.threshold_minute = minute
        if len(self.liq_samples) >= 1440:
            self.liq_p99 = quantile(list(self.liq_samples), 0.99)
        if len(self.liq_samples_300) >= 1440:
            self.liq_p99_300 = quantile(list(self.liq_samples_300), 0.99)
        if len(self.oi_samples) >= 1440:
            self.oi_p99 = quantile(list(self.oi_samples), 0.99)
        if self.seconds >= 3600:
            prior = [notional for stamp, notional in self.trade_points if second - 3600 <= stamp < second]
            self.trade_p99 = quantile(prior, 0.99) if len(prior) >= 100 else None
            self.spread_med = quantile(list(self.spreads), 0.5) if len(self.spreads) >= 3600 else None
        cutoff = second - 90000
        while self.liq_seconds and self.liq_seconds[0][0] < cutoff:
            self.liq_seconds.popleft()
        while self.trade_points and self.trade_points[0][0] < second - 7200:
            self.trade_points.popleft()
        while self.oi_points and self.oi_points[0][0] < cutoff:
            self.oi_points.popleft()

    def _signals(self, second, mid, micro, spread, depth, fresh) -> list[dict]:
        out = []
        liq_60 = self._liq_sum(second, 60)
        liq_300 = self._liq_sum(second, 300)
        buy_300, sell_300 = self._liq_sides(second, 300)
        ret_60 = self._return(mid, 60)
        if (self.liq_p99 is not None and liq_60 > self.liq_p99 and liq_60 > 0
                and ret_60 is not None and abs(ret_60) >= 0.001 and self._recent_fresh(60)):
            self._add(out, second, "liquidation_cascade", 1 if ret_60 > 0 else -1)
            self._add(out, second, "liquidation_exhaustion", -1 if ret_60 > 0 else 1)
        if (fresh and depth is not None and self.depth and self.seconds >= 60):
            total = depth[0] + depth[1]
            if total > 0:
                imbalance = (depth[0] - depth[1]) / total
                if abs(imbalance) >= 0.6:
                    self._add(out, second, "book_imbalance", 1 if imbalance > 0 else -1)
        if fresh and micro is not None and mid and spread is not None and spread <= 5 and self.seconds >= 60:
            dev = (micro - mid) / mid * BPS
            if abs(dev) >= 1:
                self._add(out, second, "microprice_deviation", 1 if dev > 0 else -1)
        if (fresh and spread is not None and self.spread_med is not None and self.spread_med > 0
                and spread >= 1 and spread >= 2 * self.spread_med):
            self._add(out, second, "spread_recovery", 0, extra={"spread_bps": spread})
        large = self._largest_trade()
        if large is not None and self.trade_p99 is not None and large[1] >= self.trade_p99:
            side, notional = large
            if self.depth and depth is not None:
                hit = depth[1] if side == "Buy" else depth[0]
                self._add(out, second, "liquidity_recovery", 0,
                          extra={"hit_depth": hit, "notional": notional, "side": side})
            self._add(out, second, "large_trade_impact", 1 if side == "Buy" else -1,
                      extra={"notional": notional, "side": side})
        oi_change = self._oi_change(second)
        if (self.oi_p99 is not None and self.liq_p99_300 is not None and oi_change is not None
                and abs(oi_change) >= self.oi_p99 and liq_300 > self.liq_p99_300):
            flow = pressure_sign(buy_300, sell_300)
            if flow != 0:
                direction = flow if oi_change > 0 else -flow
                self._add(out, second, "oi_liquidation", int(direction))
        return out

    def _add(self, out: list[dict], second: int, name: str, direction: int, extra: dict | None = None) -> None:
        if second < self.suppress.get(name, -1):
            return
        horizon = HORIZONS[name]
        due = second + 1 + horizon
        self.suppress[name] = due
        out.append({
            "hypothesis": name, "symbol": self.symbol, "signal_second": second,
            "direction": int(direction), "ref_second": second + 1, "due_second": due,
            "extra": extra or {},
        })

    def _drop_old(self, store: dict, second: int) -> None:
        for old in [key for key in store if key < second - QUOTE_RETAIN_SECONDS]:
            del store[old]

    def _keep_print(self, unbound: list, store: dict, item: tuple[str, float], received_ms: int | None) -> None:
        if received_ms is None:
            unbound.append(item)
            return
        second = int(received_ms) // 1000
        store.setdefault(second, []).append(item)
        self._drop_old(store, second)

    def _take_prints(self, unbound: list, store: dict, second: int) -> list:
        owned = list(store.pop(second, []))
        if store:
            return owned
        owned.extend(unbound)
        unbound.clear()
        return owned

    def _depth_known_by(self, second: int):
        """Last depth received before this second ended, and not older than five seconds."""
        if self.depth_by_second:
            end = (second + 1) * 1000
            best = None
            best_recv = -1
            for notionals, recv_ms in self.depth_by_second.values():
                if recv_ms >= end or end - recv_ms > 5000:
                    continue
                if recv_ms >= best_recv:
                    best = notionals
                    best_recv = recv_ms
            return best
        if self.depth_fresh and self.depth_received_ms is None:
            return self.depth_now
        return None

    def _ticker_known_by(self, second: int):
        if not self.ticker_by_second:
            return self.mark, self.index, self.oi, self.funding, self.next_funding
        end = (second + 1) * 1000
        best = None
        for item in self.ticker_by_second.values():
            if item[0] < end and (best is None or item[0] >= best[0]):
                best = item
        if best is None:
            return None, None, None, None, None
        return best[1], best[2], best[3], best[4], best[5]

    def _remember(self, second: int, mid, spread, fresh: bool, oi) -> None:
        if mid is not None:
            self.mids.append(mid)
        if spread is not None and fresh:
            self.spreads.append(spread)
        self.stale_flags.append(not fresh)
        notional = sum(value for _, value in self.liqs)
        self.liq_seconds.append((second, notional))
        buy = sum(value for side, value in self.liqs if side == "Buy")
        sell = sum(value for side, value in self.liqs if side == "Sell")
        self.liq_side_seconds.append((second, buy, sell))
        while self.liq_side_seconds and self.liq_side_seconds[0][0] < second - 90000:
            self.liq_side_seconds.popleft()
        if second % 60 == 0:
            self.liq_samples.append(self._liq_sum(second, 60))
            self.liq_samples_300.append(self._liq_sum(second, 300))
            change = self._oi_change(second)
            if change is not None:
                self.oi_samples.append(abs(change))
        for _, trade_notional in self.trades:
            self.trade_points.append((second, trade_notional))
        if oi is not None:
            self.oi_points.append((second, oi))

    def _liq_sum(self, second: int, window: int) -> float:
        # The deque keeps 25 hours. The sum only needs the recent window, from the tail.
        total = 0.0
        start = second - window
        for stamp, value in reversed(self.liq_seconds):
            if stamp <= start:
                break
            if stamp <= second:
                total += value
        if not self.liq_seconds or self.liq_seconds[-1][0] != second:
            total += sum(value for _, value in self.liqs)
        return total

    def _liq_sides(self, second: int, window: int) -> tuple[float, float]:
        buy = sell = 0.0
        if not self.liq_side_seconds or self.liq_side_seconds[-1][0] != second:
            buy = sum(value for side, value in self.liqs if side == "Buy")
            sell = sum(value for side, value in self.liqs if side == "Sell")
        start = second - window
        for stamp, buy_value, sell_value in reversed(self.liq_side_seconds):
            if stamp <= start:
                break
            if stamp <= second:
                buy += buy_value
                sell += sell_value
        return buy, sell

    def _return(self, mid, steps: int) -> float | None:
        if mid is None or len(self.mids) < steps or self.mids[-steps] <= 0:
            return None
        return mid / self.mids[-steps] - 1

    def _recent_fresh(self, steps: int) -> bool:
        if len(self.stale_flags) < steps:
            return False
        stale = sum(1 for flag in list(self.stale_flags)[-steps:] if flag)
        return stale <= steps // 6

    def _largest_trade(self) -> tuple[str, float] | None:
        if not self.trades:
            return None
        return max(self.trades, key=lambda item: item[1])

    def _oi_change(self, second: int) -> float | None:
        if self.oi is None or self.oi <= 0:
            return None
        old = None
        target = second - 300
        for stamp, value in reversed(self.oi_points):
            if stamp <= target:
                old = value
                break
        if old is None or old <= 0:
            return None
        return self.oi / old - 1


def quote_usable(quote: dict) -> bool:
    """A fill may use only a bid and ask that arrived after the signal and is not stale."""
    bid = quote.get("bid")
    ask = quote.get("ask")
    age = quote.get("age_ms")
    return bool(bid) and bool(ask) and bid > 0 and ask > bid and age is not None and 0 <= age <= QUOTE_MAX_AGE_MS


def note_prices(pending: list[dict], second: int, quote: dict) -> tuple[list[dict], list[dict]]:
    """Attach the next bid and ask. A stale or missed quote is a gap, not a zero return."""
    usable = quote_usable(quote)
    done = []
    still = []
    for item in pending:
        if item.get("gap"):
            done.append(item)
            continue
        if item["ref_second"] == second and item.get("ref_bid") is None:
            if not usable:
                item["gap"] = True
                item["gap_reason"] = "stale"
                done.append(item)
                continue
            item["ref_bid"] = quote["bid"]
            item["ref_ask"] = quote["ask"]
            item["ref_mid"] = quote.get("mid")
            item["ref_spread"] = quote.get("spread")
            item["ref_depth"] = quote.get("depth")
            item["ref_age_ms"] = quote.get("age_ms")
            item["funding"] = quote.get("funding")
            item["next_funding"] = quote.get("next_funding")
        if item["due_second"] < second or (item["due_second"] == second and item.get("ref_bid") is None):
            item["gap"] = True
            item["gap_reason"] = item.get("gap_reason") or "missed"
            done.append(item)
            continue
        if item["due_second"] == second:
            if not usable:
                item["gap"] = True
                item["gap_reason"] = "stale"
            else:
                item["out_bid"] = quote["bid"]
                item["out_ask"] = quote["ask"]
                item["out_mid"] = quote.get("mid")
                item["out_spread"] = quote.get("spread")
                item["out_depth"] = quote.get("depth")
                item["out_age_ms"] = quote.get("age_ms")
                item["gap"] = False
            done.append(item)
            continue
        still.append(item)
    return done, still


def execution_fill(direction: int, quote: dict) -> dict | None:
    """Future fill. Not called on the live sample.

    A long buys the ask and sells the bid. A short does the opposite. The spread
    is the slippage. Fee is the public taker rate twice. Funding is charged only
    when the stored funding timestamp falls inside the hold. The reference quote
    is the second after the signal. A missing, early, or stale quote is not a trade.
    """
    if direction == 0:
        return None
    entry_bid = quote.get("ref_bid")
    entry_ask = quote.get("ref_ask")
    exit_bid = quote.get("out_bid")
    exit_ask = quote.get("out_ask")
    if None in (entry_bid, entry_ask, exit_bid, exit_ask):
        return None
    for age_key in ("ref_age_ms", "out_age_ms"):
        age = quote.get(age_key)
        if age is None or age > QUOTE_MAX_AGE_MS or age < 0:
            return None
    signal_second = quote.get("signal_second")
    ref_second = quote.get("ref_second")
    due_second = quote.get("due_second")
    if None in (signal_second, ref_second, due_second):
        return None
    if int(ref_second) <= int(signal_second) or int(due_second) < int(ref_second):
        return None
    if direction > 0:
        entry, exit_price = entry_ask, exit_bid
        gross = exit_price / entry - 1
    else:
        entry, exit_price = entry_bid, exit_ask
        gross = (entry - exit_price) / entry
    if entry <= 0:
        return None
    funding_due = quote.get("next_funding")
    if funding_due is None:
        return None
    if ref_second <= int(funding_due) <= due_second:
        if quote.get("funding") is None:
            return None
        funding_cash = -direction * float(quote["funding"])
    else:
        funding_cash = 0.0
    fee = 2 * TAKER
    net = gross + funding_cash - fee
    return {
        "entry": entry, "exit": exit_price, "gross": gross, "funding": funding_cash,
        "fee": fee, "net": net, "stress": net - 2 * STRESS_SIDE,
    }


def ready_days(name: str) -> int:
    return LIQUIDATION_READY_DAYS if name in LIQUIDATION_HYPOTHESES else READY_DAYS


def ready(started_second: int, now_second: int, buckets: int, name: str) -> bool:
    """300 is a count of 5-minute buckets, not a count of raw prints."""
    return buckets >= READY_EVENTS and now_second - started_second >= ready_days(name) * 86400


# The quote-second fix went live at this second. The 14-day quality window starts
# here and does not move the hypothesis clock.
QUALITY_WINDOW_START = 1796899089
QUALITY_WINDOW_DAYS = 14


def quality_window_end() -> int:
    return QUALITY_WINDOW_START + QUALITY_WINDOW_DAYS * 86400


# The failed window stays at QUALITY_WINDOW_START. This one starts on an hour
# boundary chosen before the new collector seconds are read. It does not move
# if the first hour is quiet or late, and it does not reset the hypothesis clock.
QUALITY_WINDOW_2_START = 1797325200
QUALITY_WINDOW_2_DAYS = 14
QUALITY_FRESH_SHARE = 0.95


def quality_window_2_end() -> int:
    return QUALITY_WINDOW_2_START + QUALITY_WINDOW_2_DAYS * 86400


def seconds_to_close(last_closed: int, now: int, retain: int = QUOTE_RETAIN_SECONDS) -> tuple[int, int]:
    """Return (expire_through, flush_through).

    Seconds after last_closed through expire_through were missed and are not
    filled from a later quote. Seconds after that through flush_through are
    closed from the quote stored in that same second.
    """
    flush_through = int(now) - 1
    if flush_through <= int(last_closed):
        return int(last_closed), int(last_closed)
    oldest = flush_through - int(retain) + 1
    expire_through = int(last_closed)
    if oldest > int(last_closed) + 1:
        expire_through = oldest - 1
    return expire_through, flush_through


def evaluation_block_reasons(started: int, now: int, buckets: int, name: str, *, quality_ok: bool) -> list[str]:
    """Empty only when the original sample, the quality window, and a quality pass all hold."""
    reasons = []
    if not ready(started, now, buckets, name):
        reasons.append("sample")
    if now < quality_window_end():
        reasons.append("quality_window")
    if not quality_ok:
        reasons.append("quality")
    return reasons


def level1_update(previous: int | None, update_id) -> str:
    """How to treat one orderbook.1 snapshot.

    Bybit repeats a level-1 snapshot with the same update id after three quiet
    seconds. That repeat confirms the book. It is not a trade duplicate and it
    is not a sequence gap. An older id is late and is ignored. u=1 is a restart
    snapshot and replaces the book.
    """
    if update_id is None:
        return "apply"
    current = int(update_id)
    if previous is None or current == 1 or current > previous:
        return "apply"
    if current == previous:
        return "same"
    return "ignore"
