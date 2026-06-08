"""
pairs_strategy.py
=================
Market-neutral pairs-trading strategy and backtest.

Trade logic (classic z-score reversion on the spread):

    enter LONG spread  (long A, short beta*B)  when z < -entry
    enter SHORT spread (short A, long beta*B)   when z > +entry
    exit to flat                                when |z| < exit

The position is held in "spread units". Daily P&L is the position applied to
the spread's change, net of transaction costs on every position change. As with
the backtest framework, the signal is lagged one bar to avoid look-ahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PairsBacktest:
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.Series
    n_trades: int


def generate_signal(z: pd.Series, entry: float = 2.0, exit: float = 0.5) -> pd.Series:
    """
    Convert a z-score series into a {-1, 0, +1} spread position with hysteresis:
    open at |z| > entry, close at |z| < exit, otherwise hold the prior state.
    """
    pos = np.zeros(len(z))
    state = 0.0
    zv = z.to_numpy()
    for i, zi in enumerate(zv):
        if np.isnan(zi):
            pos[i] = 0.0
            continue
        if state == 0.0:
            if zi > entry:
                state = -1.0          # spread rich -> short spread
            elif zi < -entry:
                state = 1.0           # spread cheap -> long spread
        else:
            if abs(zi) < exit:
                state = 0.0           # reverted -> close
        pos[i] = state
    return pd.Series(pos, index=z.index, name="position")


def backtest_pairs(
    spread: pd.Series,
    signal: pd.Series,
    cost_bps: float = 5.0,
    risk_frac: float = 0.01,
) -> PairsBacktest:
    """
    Backtest a spread position. Returns are computed on the spread's daily
    change, normalized by its rolling scale, then sized so that a one-standard-
    deviation spread move corresponds to `risk_frac` of capital (default 1%).
    """
    # Lag one bar (no look-ahead).
    position = signal.shift(1).fillna(0.0)

    # Daily change in spread, normalized by a rolling scale for stability.
    spread_change = spread.diff().fillna(0.0)
    scale = spread.rolling(30).std().bfill().replace(0, np.nan).ffill()
    norm_pnl = position * spread_change / scale * risk_frac

    turnover = position.diff().abs().fillna(0.0)
    cost = turnover * (cost_bps / 10_000.0) * risk_frac

    # Daily P&L in capital terms. A market-neutral spread book is modeled with
    # ADDITIVE P&L: a single large daily move cannot drive the book below zero
    # the way naive return-compounding would.
    returns = (norm_pnl - cost).fillna(0.0)
    equity_curve = 1.0 + returns.cumsum()
    n_trades = int((turnover > 0).sum())

    return PairsBacktest(
        equity_curve=equity_curve,
        returns=returns,
        positions=position,
        n_trades=n_trades,
    )
