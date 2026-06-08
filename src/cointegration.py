"""
cointegration.py
================
Statistical tooling for pairs trading.

A pair is tradable if the two price series are *cointegrated*: although each is
non-stationary (a random walk), a linear combination of them is mean-reverting.
We:

  1. Estimate the hedge ratio beta by OLS:  P_a = alpha + beta * P_b + spread
  2. Test the spread for stationarity (Engle-Granger via ADF).
  3. Convert the spread into a rolling z-score for trade signals.

The hedge ratio and z-score are exactly the regression residual concepts from
classical statistics, applied to two assets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CointegrationResult:
    alpha: float
    beta: float                 # hedge ratio
    spread: pd.Series           # P_a - (alpha + beta * P_b)
    adf_stat: float
    adf_pvalue: float
    is_cointegrated: bool

    def summary(self) -> str:
        verdict = "COINTEGRATED" if self.is_cointegrated else "not cointegrated"
        return (
            f"hedge ratio beta = {self.beta:.4f}\n"
            f"ADF statistic     = {self.adf_stat:.4f}\n"
            f"ADF p-value       = {self.adf_pvalue:.4f}\n"
            f"verdict           = {verdict} (5% level)"
        )


def estimate_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> tuple[float, float, pd.Series]:
    """OLS of price_a on price_b. Returns (alpha, beta, spread)."""
    x = price_b.to_numpy(dtype=float)
    y = price_a.to_numpy(dtype=float)
    beta, alpha = np.polyfit(x, y, 1)
    spread = pd.Series(y - (alpha + beta * x), index=price_a.index, name="spread")
    return float(alpha), float(beta), spread


def test_cointegration(
    price_a: pd.Series,
    price_b: pd.Series,
    significance: float = 0.05,
) -> CointegrationResult:
    """
    Engle-Granger two-step test: regress, then ADF-test the residual spread.
    Falls back to a self-contained ADF if statsmodels is unavailable.
    """
    alpha, beta, spread = estimate_hedge_ratio(price_a, price_b)

    try:
        from statsmodels.tsa.stattools import adfuller
        adf_stat, adf_p = adfuller(spread.dropna(), autolag="AIC")[:2]
    except ImportError:  # pragma: no cover
        adf_stat, adf_p = _adf_fallback(spread.dropna().to_numpy())

    return CointegrationResult(
        alpha=alpha, beta=beta, spread=spread,
        adf_stat=float(adf_stat), adf_pvalue=float(adf_p),
        is_cointegrated=bool(adf_p < significance),
    )


def zscore(spread: pd.Series, window: int = 30) -> pd.Series:
    """Rolling z-score of the spread — the trade signal driver."""
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return (spread - mean) / std


def _adf_fallback(x: np.ndarray) -> tuple[float, float]:
    """
    Minimal Augmented Dickey-Fuller (no lags) for environments without
    statsmodels. Returns (t-stat, approximate p-value).
    """
    dx = np.diff(x)
    xlag = x[:-1]
    xlag_c = np.vstack([xlag, np.ones_like(xlag)]).T
    coef, *_ = np.linalg.lstsq(xlag_c, dx, rcond=None)
    resid = dx - xlag_c @ coef
    n = len(dx)
    se = np.sqrt((resid @ resid) / (n - 2) / np.sum((xlag - xlag.mean()) ** 2))
    tstat = coef[0] / se
    # Rough MacKinnon-style p-value approximation.
    pvalue = float(np.clip(np.exp(1.0 + 0.7 * tstat), 0, 1))
    return float(tstat), pvalue
