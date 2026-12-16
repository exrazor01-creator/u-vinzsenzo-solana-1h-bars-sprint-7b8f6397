"""Solana 1H Bars Sprint bot for bars-replay/v1 (pure stdlib, deterministic).

The final window is only 72 hourly bars with no warm-up, and the bar to
beat is an equal-weight buy-and-hold of all seven symbols.  Sitting in
cash until a long lookback fills would forfeit a quarter of the window,
so the bot opens with a modest defensive stake (the steadier large
names, 15% gross) and makes its first rotation decision after 18 bars,
then every 18 bars.  Rotations rank the universe by vol-scaled
multi-horizon momentum (6/12/24h) plus an EMA trend term, hold the top
three names that clear a score threshold at up to the 25% cap each, and
scale gross exposure by a market-regime dial (median 24h return and
breadth above the slow EMA): near-fully invested in a broad uptrend,
mostly cash in a broad downtrend, which is where buy-and-hold bleeds.
A -3.5% stop exits holdings whose momentum has also gone weak between
rotations.  Rebalances are two-phase (sells one bar, buys the next,
since a sell's proceeds cannot fund a same-reply buy) and a dead-band
keeps fee churn (10 bps fee + 5 bps slippage + impact per leg) low.
A late guardrail top-up guarantees the minimum-trades bar is met even
in a flat window where targets barely move.

Deterministic: no clock, no environment, no randomness; ties break by
symbol name.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- parameters (plateau choices, checked on the dev window) ---------------
FIRST_ROTATION = 18         # bars of history before the first rotation
REBALANCE_EVERY = 18       # bars between rotation decisions after that
TOP_N = 3                  # symbols held after a rotation
MAX_WEIGHT = 0.25          # harness cap is 2500 bps; stay at it, never over
SCORE_THRESHOLD = 0.5      # a pick must trend, not merely rank first
DEAD_BAND = 0.05           # ignore target moves smaller than 5% of equity
STOP_LOSS = -0.035          # exit a holding down this much with weak momentum
SLIPPAGE_BPS = 150         # bound on open-vs-close move + impact
MIN_TRADE_FRAC = 0.008     # skip dust orders below 0.8% of equity
OPENING_WEIGHT = 0.05      # per defensive name on the first tradable bar
DEFENSIVE = ("WETH", "JITOSOL", "SOL")  # steadier names / parking spot
MIN_TRADES = 8             # guardrail: at least this many trades

closes = {}            # symbol -> [close, ...] in arrival order
pending_buys = None    # dict symbol -> target weight, to buy next bar
started = False
next_rotation = FIRST_ROTATION
orders_sent = 0


def ema(values, span):
    if not values:
        return None
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def ret(values, bars):
    if len(values) <= bars or values[-1 - bars] <= 0:
        return None
    return values[-1] / values[-1 - bars] - 1.0


def realised_vol(values, bars=24):
    tail = values[-(bars + 1):]
    if len(tail) < 4:
        return 0.01
    rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail)) if tail[i - 1] > 0]
    if len(rets) < 3:
        return 0.01
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0005)


def score(symbol):
    """Vol-scaled momentum over 6/12/24h, EMA trend term, stretch penalty."""
    v = closes.get(symbol) or []
    if len(v) < 3:
        return None
    vol = realised_vol(v)
    total, weight = 0.0, 0.0
    for bars, w in ((6, 0.45), (12, 0.35), (24, 0.20)):
        r = ret(v, bars)
        if r is None:
            r = ret(v, len(v) - 1)
        if r is None:
            continue
        total += w * r / (vol * math.sqrt(bars))
        weight += w
    if weight == 0:
        return None
    total /= weight
    fast, slow = ema(v, 12), ema(v, 36)
    if fast and slow:
        total += 0.6 if fast > slow else -0.6
    if slow:
        stretch = v[-1] / slow - 1.0
        if stretch > 0.08:
            total -= (stretch - 0.08) * 4.0
    return total


def market_regime(symbols):
    """Gross-exposure target in [0.25, 0.96] from median return + breadth."""
    rets, above, counted = [], 0, 0
    for s in symbols:
        v = closes.get(s) or []
        r = ret(v, 24)
        if r is None:
            r = ret(v, len(v) - 1) if len(v) > 1 else None
        if r is not None:
            rets.append(r)
        slow = ema(v, 36)
        if slow:
            counted += 1
            if v[-1] > slow:
                above += 1
    if not rets:
        return 0.70
    rets.sort()
    median = rets[len(rets) // 2]
    breadth = above / counted if counted else 0.5
    exposure = 0.62 + 2.2 * median + 0.35 * (breadth - 0.5)
    return max(0.30, min(0.96, exposure))


def target_weights(state):
    symbols = [s for s in sorted(state.symbols) if closes.get(s)]
    scored = [(score(s), s) for s in symbols]
    scored = [(sc, s) for sc, s in scored if sc is not None]
    if not scored:
        return {}
    scored.sort(key=lambda x: (-x[0], x[1]))
    exposure = market_regime(symbols)
    picks = [(sc, s) for sc, s in scored[:TOP_N] if sc > SCORE_THRESHOLD]
    if not picks:
        # nothing trends up: park a small stake in the steadiest names
        picks = [(0.0, s) for s in DEFENSIVE if s in symbols][:2]
        exposure = min(exposure, 0.30)
        if not picks:
            return {}
    raw = {}
    for rank, (sc, s) in enumerate(picks):
        raw[s] = max(0.35, 1.0 + 0.25 * sc) / (1.0 + 0.35 * rank)
    total = sum(raw.values())
    weights = {s: min(MAX_WEIGHT, exposure * w / total) for s, w in raw.items()}
    # redistribute any cap overflow to uncapped picks, once
    overflow = exposure - sum(weights.values())
    if overflow > 0.005:
        room = [s for s in sorted(weights) if weights[s] < MAX_WEIGHT - 1e-9]
        for s in room:
            add = min(overflow / max(len(room), 1), MAX_WEIGHT - weights[s])
            weights[s] += add
            overflow -= add
    return weights


def current_weights(state):
    out = {}
    if state.equity <= 0:
        return out
    for symbol, holding in state.positions.items():
        out[symbol] = state.value(symbol, holding.qty) / state.equity
    return out


def sell_orders(state, targets):
    orders = []
    current = current_weights(state)
    for symbol in sorted(current):
        want = targets.get(symbol, 0.0)
        excess = current[symbol] - want
        if excess <= DEAD_BAND and want > 0:
            continue
        if excess < MIN_TRADE_FRAC:
            continue
        holding = state.positions[symbol]
        frac = min(1.0, excess / current[symbol]) if current[symbol] > 0 else 1.0
        qty = int(holding.qty * frac)
        if qty <= 0:
            continue
        if frac > 0.97:
            qty = holding.qty
        orders.append({"side": "sell", "symbol": symbol, "qty": qty,
                       "max_slippage_bps": SLIPPAGE_BPS})
    return orders


def buy_orders(state, targets):
    orders = []
    current = current_weights(state)
    cash = state.cash
    # strongest target first, so cash starvation hits the weakest pick
    for symbol in sorted(targets, key=lambda s: (-targets[s], s)):
        deficit = targets[symbol] - current.get(symbol, 0.0)
        if deficit < MIN_TRADE_FRAC:
            continue
        if deficit <= DEAD_BAND and current.get(symbol, 0.0) > 0:
            continue
        amount = int(deficit * state.equity)
        amount = min(amount, cash, state.weight_room(symbol))
        if amount < int(MIN_TRADE_FRAC * state.equity):
            continue
        orders.append({"side": "buy", "symbol": symbol,
                       "notional_quote_units": amount,
                       "max_slippage_bps": SLIPPAGE_BPS})
        cash -= amount
    return orders


def stop_orders(state):
    orders = []
    for symbol in sorted(state.positions):
        holding = state.positions[symbol]
        value = state.value(symbol, holding.qty)
        if holding.cost <= 0 or value <= 0:
            continue
        pnl = value / holding.cost - 1.0
        sc = score(symbol)
        if pnl <= STOP_LOSS and (sc is None or sc < 0.5):
            orders.append({"side": "sell", "symbol": symbol, "qty": holding.qty,
                           "max_slippage_bps": SLIPPAGE_BPS})
    return orders


def guardrail_topup(state):
    """Late-window insurance for the minimum-trades guardrail.

    Only fires from bar 56 if fewer than MIN_TRADES orders have been
    sent (a flat window where rotations barely traded): trim the
    largest holding by ~2% of equity, one order per bar.
    """
    if state.seq < 56 or orders_sent >= MIN_TRADES or not state.positions:
        return []
    current = current_weights(state)
    symbol = max(sorted(current), key=lambda s: current[s])
    holding = state.positions[symbol]
    frac = min(0.5, 0.02 / current[symbol]) if current[symbol] > 0 else 0.0
    qty = int(holding.qty * frac)
    if qty <= 0:
        return []
    return [{"side": "sell", "symbol": symbol, "qty": qty,
             "max_slippage_bps": SLIPPAGE_BPS}]


def on_batch(state, batch):
    global pending_buys, started, next_rotation, orders_sent
    for bar in batch.get("bars", []):
        closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
    if state.warming_up:
        return []
    seq = state.seq
    orders = []

    if pending_buys is not None:
        # phase two of a rotation: spend the cash the sells freed
        targets, pending_buys = pending_buys, None
        orders = buy_orders(state, targets)
    elif not started:
        started = True
        # No history yet: a modest defensive stake so an opening rally
        # is not missed entirely, sized so a downtrend opening costs
        # far less than buy-and-hold's full exposure.
        symbols = [s for s in sorted(state.symbols) if closes.get(s)]
        opening = {s: OPENING_WEIGHT for s in DEFENSIVE if s in symbols}
        if not opening:
            opening = {s: 0.30 / len(symbols) for s in symbols} if symbols else {}
        orders = buy_orders(state, opening)
    else:
        orders = stop_orders(state)
        if not orders and seq >= next_rotation:
            next_rotation = seq + REBALANCE_EVERY
            targets = target_weights(state)
            sells = sell_orders(state, targets)
            if sells:
                pending_buys = targets
                orders = sells
            else:
                orders = buy_orders(state, targets)
        if not orders:
            orders = guardrail_topup(state)

    orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
