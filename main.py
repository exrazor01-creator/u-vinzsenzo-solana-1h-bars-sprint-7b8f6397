"""Hourly momentum rotation for a 72-bar, no-warm-up replay window.

Design notes
------------
The scoring window is short (72 hourly bars) and the benchmark is an
equal-weight buy-and-hold, so the bot cannot afford to sit idle while
long indicators warm up, nor can it afford full exposure in a broad
sell-off.  It therefore works in three phases:

1. Opening stake.  On the first tradable bar it buys a small defensive
   basket (WETH, JITOSOL, SOL at 5% each, 15% gross).  That keeps some
   participation if the window opens with a rally, while costing far
   less than buy-and-hold if it opens with a slide.

2. Rotations.  The first rotation happens once 18 bars of history are
   in, then every 18 bars.  Each symbol is scored by volatility-scaled
   momentum over 6/12/24 hours, nudged by whether its fast EMA (12)
   sits above its slow EMA (36), and penalised when price is stretched
   far above the slow EMA.  The best three symbols scoring above 0.5
   are held, each capped at 25% of equity.  Gross exposure follows a
   regime dial built from the median 24h return and the share of
   symbols above their slow EMA, ranging from 30% in a broad downtrend
   to 96% in a broad uptrend.  If nothing scores well enough, the bot
   parks at most 30% in the two steadiest defensive names instead of
   forcing trades.

3. Risk control between rotations.  A holding down 3.5% from cost with
   weak momentum is sold outright.  Rebalances are two-phase -- sells
   on one bar, buys on the next -- because sale proceeds cannot fund a
   buy in the same reply.  A 5%-of-equity dead-band suppresses small
   target changes so fees (10 bps plus slippage and impact per leg)
   do not eat the edge.  Finally, from bar 56 a top-up trim guarantees
   the minimum-trades guardrail is reachable even in a flat window.

Everything is deterministic: no clock, no environment, no randomness,
and every tie breaks on the symbol name.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- strategy constants -----------------------------------------------------
FIRST_DECISION_BAR = 18      # history needed before the first rotation
ROTATION_INTERVAL = 18       # bars between later rotations
HOLDINGS_TARGET = 3          # names kept after a rotation
POSITION_CAP = 0.25          # harness limit is 2500 bps per symbol
MIN_SCORE = 0.5              # a pick must actually be trending
REBALANCE_TOLERANCE = 0.05   # ignore target drift under 5% of equity
STOP_TRIGGER = -0.035        # loss from cost that arms the stop
SLIPPAGE_LIMIT_BPS = 150     # bound covering open-vs-close move + impact
DUST_FRACTION = 0.008        # skip orders under 0.8% of equity
OPENING_SLICE = 0.05         # per defensive name on the opening bar
DEFENSIVE_NAMES = ("WETH", "JITOSOL", "SOL")
PARKING_CAP = 0.30           # most the bot parks when nothing trends
EXPOSURE_FLOOR = 0.30
EXPOSURE_CEILING = 0.96
TRADE_FLOOR = 8              # minimum-trades guardrail
TOPUP_START_BAR = 56         # when the guardrail top-up may begin

# Momentum horizons and their weights in the score.  The 6h leg leads
# because rotations are 18 bars apart: fresher momentum is the better
# predictor over the holding period, while the 24h leg still anchors
# the score against one-bar noise.
HORIZONS = ((6, 0.45), (12, 0.35), (24, 0.20))


def exponential_average(series, span):
    """EMA of a close series, seeded with the first observation."""
    if not series:
        return None
    smoothing = 2.0 / (span + 1.0)
    level = series[0]
    for value in series[1:]:
        level += smoothing * (value - level)
    return level


def lookback_return(series, bars):
    """Simple return over the last ``bars`` closes, or None if short."""
    if len(series) <= bars or series[-1 - bars] <= 0:
        return None
    return series[-1] / series[-1 - bars] - 1.0


def hourly_volatility(series, window=24):
    """Std-dev of recent hourly log returns, floored to avoid blow-ups."""
    tail = series[-(window + 1):]
    if len(tail) < 4:
        return 0.01
    steps = [
        math.log(tail[i] / tail[i - 1])
        for i in range(1, len(tail))
        if tail[i - 1] > 0
    ]
    if len(steps) < 3:
        return 0.01
    centre = sum(steps) / len(steps)
    variance = sum((step - centre) ** 2 for step in steps) / len(steps)
    return max(math.sqrt(variance), 0.0005)


class RotationBot:
    """Stateful handler: history, pending buys, and the rotation clock."""

    def __init__(self):
        self.history = {}        # symbol -> closes in arrival order
        self.queued_targets = None  # buys waiting for the bar after sells
        self.opened = False
        self.rotation_due = FIRST_DECISION_BAR
        self.orders_placed = 0

    # -- scoring -------------------------------------------------------------
    def trend_score(self, symbol):
        """Vol-scaled multi-horizon momentum with EMA and stretch terms."""
        series = self.history.get(symbol) or []
        if len(series) < 3:
            return None
        vol = hourly_volatility(series)
        weighted, weights_used = 0.0, 0.0
        for bars, weight in HORIZONS:
            move = lookback_return(series, bars)
            if move is None:
                # Short history: fall back to whatever span exists.
                move = lookback_return(series, len(series) - 1)
            if move is None:
                continue
            weighted += weight * move / (vol * math.sqrt(bars))
            weights_used += weight
        if weights_used == 0:
            return None
        score = weighted / weights_used

        fast = exponential_average(series, 12)
        slow = exponential_average(series, 36)
        if fast and slow:
            score += 0.6 if fast > slow else -0.6
        if slow:
            stretch = series[-1] / slow - 1.0
            if stretch > 0.08:
                # Extended names mean-revert; fade the score past +8%.
                score -= (stretch - 0.08) * 4.0
        return score

    def regime_exposure(self, symbols):
        """Gross exposure from the median 24h return and EMA breadth."""
        moves = []
        above_slow = 0
        with_slow = 0
        for symbol in symbols:
            series = self.history.get(symbol) or []
            move = lookback_return(series, 24)
            if move is None and len(series) > 1:
                move = lookback_return(series, len(series) - 1)
            if move is not None:
                moves.append(move)
            slow = exponential_average(series, 36)
            if slow:
                with_slow += 1
                if series[-1] > slow:
                    above_slow += 1
        if not moves:
            return 0.70
        moves.sort()
        median_move = moves[len(moves) // 2]
        breadth = above_slow / with_slow if with_slow else 0.5
        dial = 0.62 + 2.2 * median_move + 0.35 * (breadth - 0.5)
        return max(EXPOSURE_FLOOR, min(EXPOSURE_CEILING, dial))

    def desired_weights(self, state):
        """Target weight per symbol for the next rotation."""
        symbols = [s for s in sorted(state.symbols) if self.history.get(s)]
        ranked = []
        for symbol in symbols:
            score = self.trend_score(symbol)
            if score is not None:
                ranked.append((score, symbol))
        if not ranked:
            return {}
        ranked.sort(key=lambda item: (-item[0], item[1]))

        exposure = self.regime_exposure(symbols)
        picks = [item for item in ranked[:HOLDINGS_TARGET] if item[0] > MIN_SCORE]
        if not picks:
            # No uptrend anywhere: park a little in the steadiest names
            # rather than chase the least-bad momentum.
            picks = [(0.0, s) for s in DEFENSIVE_NAMES if s in symbols][:2]
            exposure = min(exposure, PARKING_CAP)
            if not picks:
                return {}

        # Stronger scores and earlier ranks get more of the exposure.
        raw = {}
        for rank, (score, symbol) in enumerate(picks):
            raw[symbol] = max(0.35, 1.0 + 0.25 * score) / (1.0 + 0.35 * rank)
        raw_total = sum(raw.values())
        weights = {
            symbol: min(POSITION_CAP, exposure * share / raw_total)
            for symbol, share in raw.items()
        }
        # Hand cap overflow to picks still under the cap.  Iterate:
        # when one pick fills to the cap mid-distribution, its unused
        # share should flow to the remaining picks, not stay in cash.
        overflow = exposure - sum(weights.values())
        while overflow > 0.005:
            room = [s for s in sorted(weights) if weights[s] < POSITION_CAP - 1e-9]
            if not room:
                break
            progressed = False
            for symbol in room:
                extra = min(overflow / len(room),
                            POSITION_CAP - weights[symbol])
                if extra > 1e-12:
                    weights[symbol] += extra
                    overflow -= extra
                    progressed = True
            if not progressed:
                break
        return weights

    # -- order construction ----------------------------------------------------
    def held_weights(self, state):
        if state.equity <= 0:
            return {}
        return {
            symbol: state.value(symbol, holding.qty) / state.equity
            for symbol, holding in state.positions.items()
        }

    def sell_side(self, state, targets):
        """Trim or exit holdings that sit above their target weight."""
        orders = []
        held = self.held_weights(state)
        for symbol in sorted(held):
            wanted = targets.get(symbol, 0.0)
            surplus = held[symbol] - wanted
            if wanted > 0 and surplus <= REBALANCE_TOLERANCE:
                continue
            if surplus < DUST_FRACTION:
                continue
            holding = state.positions[symbol]
            share = min(1.0, surplus / held[symbol]) if held[symbol] > 0 else 1.0
            qty = int(holding.qty * share)
            if qty <= 0:
                continue
            if share > 0.97:
                qty = holding.qty
            orders.append({
                "side": "sell",
                "symbol": symbol,
                "qty": qty,
                "max_slippage_bps": SLIPPAGE_LIMIT_BPS,
            })
        return orders

    def buy_side(self, state, targets):
        """Fill target deficits, strongest target first if cash runs short."""
        orders = []
        held = self.held_weights(state)
        cash_left = state.cash
        for symbol in sorted(targets, key=lambda s: (-targets[s], s)):
            shortfall = targets[symbol] - held.get(symbol, 0.0)
            if shortfall < DUST_FRACTION:
                continue
            if held.get(symbol, 0.0) > 0 and shortfall <= REBALANCE_TOLERANCE:
                continue
            amount = int(shortfall * state.equity)
            amount = min(amount, cash_left, state.weight_room(symbol))
            if amount < int(DUST_FRACTION * state.equity):
                continue
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": amount,
                "max_slippage_bps": SLIPPAGE_LIMIT_BPS,
            })
            cash_left -= amount
        return orders

    def stop_exits(self, state):
        """Sell holdings down past the stop whose momentum is also weak."""
        orders = []
        for symbol in sorted(state.positions):
            holding = state.positions[symbol]
            worth = state.value(symbol, holding.qty)
            if holding.cost <= 0 or worth <= 0:
                continue
            gain = worth / holding.cost - 1.0
            score = self.trend_score(symbol)
            if gain <= STOP_TRIGGER and (score is None or score < MIN_SCORE):
                orders.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_LIMIT_BPS,
                })
        return orders

    def guardrail_trim(self, state):
        """Late top-up so a flat window still reaches the trade floor.

        From bar 56, if fewer than eight orders have gone out, trim the
        largest holding by about 2% of equity, one order per bar.
        """
        if state.seq < TOPUP_START_BAR or self.orders_placed >= TRADE_FLOOR:
            return []
        if not state.positions:
            return []
        held = self.held_weights(state)
        symbol = max(sorted(held), key=lambda s: held[s])
        holding = state.positions[symbol]
        share = min(0.5, 0.02 / held[symbol]) if held[symbol] > 0 else 0.0
        qty = int(holding.qty * share)
        if qty <= 0:
            return []
        return [{
            "side": "sell",
            "symbol": symbol,
            "qty": qty,
            "max_slippage_bps": SLIPPAGE_LIMIT_BPS,
        }]

    # -- main loop -------------------------------------------------------------
    def handle(self, state, batch):
        for bar in batch.get("bars", []):
            self.history.setdefault(bar["symbol"], []).append(int(bar["c"]))
        if state.warming_up:
            return []

        if self.queued_targets is not None:
            # Second phase of a rotation: spend what the sells freed.
            targets, self.queued_targets = self.queued_targets, None
            orders = self.buy_side(state, targets)
        elif not self.opened:
            self.opened = True
            symbols = [s for s in sorted(state.symbols) if self.history.get(s)]
            opening = {s: OPENING_SLICE for s in DEFENSIVE_NAMES if s in symbols}
            if not opening and symbols:
                opening = {s: 0.30 / len(symbols) for s in symbols}
            orders = self.buy_side(state, opening)
        else:
            orders = self.stop_exits(state)
            if not orders and state.seq >= self.rotation_due:
                self.rotation_due = state.seq + ROTATION_INTERVAL
                targets = self.desired_weights(state)
                sells = self.sell_side(state, targets)
                if sells:
                    self.queued_targets = targets
                    orders = sells
                else:
                    orders = self.buy_side(state, targets)
            if not orders:
                orders = self.guardrail_trim(state)

        self.orders_placed += len(orders)
        return orders


BOT = RotationBot()


def on_batch(state, batch):
    return BOT.handle(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
