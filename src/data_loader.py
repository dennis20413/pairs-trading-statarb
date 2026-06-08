"""
data_loader.py
==============
Load a pair of price series from Yahoo! Finance, or generate a deterministic
synthetic *cointegrated* pair so the project runs without a network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_pair(ticker_a: str, ticker_b: str, start: str, end: str) -> pd.DataFrame:
    """Download two close-price series and align them. Requires yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install yfinance to download live data") from exc

    raw = yf.download([ticker_a, ticker_b], start=start, end=end, progress=False)
    close = raw["Close"].dropna()
    close.columns = [ticker_a, ticker_b]
    return close


def synthetic_pair(n: int = 750, seed: int = 7) -> pd.DataFrame:
    """
    Build a cointegrated pair: a shared stochastic trend (random walk) plus a
    stationary, mean-reverting spread. By construction the two series are
    cointegrated, so the strategy has something real to trade.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)

    common = np.cumsum(rng.normal(0, 1.0, n)) + 100.0     # shared trend

    # Mean-reverting (AR(1)) spread.
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.6)

    a = common + 0.5 * spread + 20.0
    b = common - 0.5 * spread

    return pd.DataFrame({"A": a, "B": b}, index=dates)
