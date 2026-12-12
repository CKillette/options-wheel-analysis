"""A small, transparent simulator for the options "wheel" strategy.

The wheel alternates between two steps on one stock:
  1. Sell a cash-secured put. If it expires in the money, you are assigned shares.
  2. While holding shares, sell a covered call. If it expires in the money,
     the shares are called away and you start again at step 1.

Everything here runs on SIMULATED prices (geometric Brownian motion) and
Black-Scholes option prices. It is a teaching model, not a trading system.

Simplifications (deliberate, to keep the logic readable):
  * One stock, one contract's worth of capital (normalised to one share).
  * Options are sold at the start of each cycle and held to expiry.
  * No commissions, bid/ask spreads, early assignment, dividends or taxes.
  * Cash earns the risk-free rate `r` between cycles (the same rate used to
    price the options). Buy-and-hold is fully invested and earns no interest.
  * Put strikes are capped at available cash, so puts stay cash-secured.
  * Equity and drawdown are measured at cycle ends, not every day.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# Price simulation
# --------------------------------------------------------------------------
def simulate_prices(n_paths: int, n_cycles: int, s0: float = 100.0,
                    mu: float = 0.08, sigma: float = 0.25,
                    days_per_cycle: int = 21, seed: int = 7) -> np.ndarray:
    """Geometric Brownian motion daily prices, shape (n_paths, n_cycles*days+1)."""
    rng = np.random.default_rng(seed)
    n_steps = n_cycles * days_per_cycle
    dt = 1.0 / TRADING_DAYS
    shocks = rng.standard_normal((n_paths, n_steps))
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * shocks
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


# --------------------------------------------------------------------------
# Black-Scholes pricing and delta-based strike selection
# --------------------------------------------------------------------------
def _d1_d2(s, k, t, r, iv):
    d1 = (np.log(s / k) + (r + 0.5 * iv ** 2) * t) / (iv * np.sqrt(t))
    return d1, d1 - iv * np.sqrt(t)


def bs_put(s, k, t, r, iv):
    d1, d2 = _d1_d2(s, k, t, r, iv)
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


def bs_call(s, k, t, r, iv):
    d1, d2 = _d1_d2(s, k, t, r, iv)
    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


def put_strike_for_delta(s, t, r, iv, delta):
    """Strike whose put has absolute delta `delta` (e.g. 0.30)."""
    d1 = norm.ppf(1 - delta)
    return s * np.exp(-d1 * iv * np.sqrt(t) + (r + 0.5 * iv ** 2) * t)


def call_strike_for_delta(s, t, r, iv, delta):
    """Strike whose call has delta `delta` (e.g. 0.30)."""
    d1 = norm.ppf(delta)
    return s * np.exp(-d1 * iv * np.sqrt(t) + (r + 0.5 * iv ** 2) * t)


# --------------------------------------------------------------------------
# The wheel
# --------------------------------------------------------------------------
def run_wheel(prices: np.ndarray, iv: float, put_delta: float = 0.30,
              call_delta: float = 0.30, r: float = 0.04,
              days_per_cycle: int = 21, collect_trades: bool = False):
    """Run the wheel on every path at once.

    Returns equity with shape (n_paths, n_cycles + 1), measured at cycle ends.
    If collect_trades is True, also returns a list of per-cycle dicts for path 0.
    """
    n_paths = prices.shape[0]
    n_cycles = (prices.shape[1] - 1) // days_per_cycle
    t = days_per_cycle / TRADING_DAYS

    cash = prices[:, 0].copy()           # capital = cost of one share at the start
    holds = np.zeros(n_paths, dtype=bool)
    basis = np.zeros(n_paths)            # strike at which shares were acquired
    equity = np.empty((n_paths, n_cycles + 1))
    equity[:, 0] = cash
    trades = []

    for c in range(n_cycles):
        cash *= np.exp(r * t)            # cash earns the risk-free rate each cycle
        s = prices[:, c * days_per_cycle]
        s_end = prices[:, (c + 1) * days_per_cycle]

        k_put = np.minimum(put_strike_for_delta(s, t, r, iv, put_delta), cash)
        # Never sell a call below the price paid for the shares.
        k_call = np.maximum(call_strike_for_delta(s, t, r, iv, call_delta), basis)

        prem_put = bs_put(s, k_put, t, r, iv)
        prem_call = bs_call(s, k_call, t, r, iv)

        selling_put = ~holds
        cash += np.where(selling_put, prem_put, prem_call)

        assigned = selling_put & (s_end < k_put)
        called_away = holds & (s_end > k_call)

        cash -= np.where(assigned, k_put, 0.0)
        cash += np.where(called_away, k_call, 0.0)
        basis = np.where(assigned, k_put, basis)
        holds = (holds & ~called_away) | assigned
        equity[:, c + 1] = cash + np.where(holds, s_end, 0.0)

        if collect_trades:
            trades.append({
                "cycle": c + 1,
                "action": "sell put" if selling_put[0] else "sell call",
                "stock_price": float(s[0]),
                "strike": float(k_put[0] if selling_put[0] else k_call[0]),
                "premium": float(prem_put[0] if selling_put[0] else prem_call[0]),
                "expiry_price": float(s_end[0]),
                "outcome": ("assigned" if assigned[0] else
                            "called away" if called_away[0] else "expired worthless"),
            })

    return (equity, trades) if collect_trades else equity


def buy_and_hold(prices: np.ndarray, days_per_cycle: int = 21) -> np.ndarray:
    """Equity of simply owning the stock, sampled at the same cycle ends."""
    return prices[:, ::days_per_cycle]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def summarize(equity: np.ndarray, days_per_cycle: int = 21) -> dict:
    """Return distribution statistics across paths."""
    total_ret = equity[:, -1] / equity[:, 0] - 1
    cycle_ret = equity[:, 1:] / equity[:, :-1] - 1
    ann_vol = cycle_ret.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS / days_per_cycle)
    running_max = np.maximum.accumulate(equity, axis=1)
    max_dd = ((equity - running_max) / running_max).min(axis=1)
    return {
        "mean_return": float(total_ret.mean()),
        "median_return": float(np.median(total_ret)),
        "p5_return": float(np.percentile(total_ret, 5)),
        "p95_return": float(np.percentile(total_ret, 95)),
        "prob_loss": float((total_ret < 0).mean()),
        "avg_ann_vol": float(ann_vol.mean()),
        "avg_max_drawdown": float(max_dd.mean()),
        "worst_max_drawdown": float(max_dd.min()),
    }
