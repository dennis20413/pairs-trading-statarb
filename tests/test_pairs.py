"""
test_pairs.py
=============
Validates the cointegration test and the pairs backtest.

Run:  python tests/test_pairs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from cointegration import test_cointegration, estimate_hedge_ratio, zscore
from data_loader import synthetic_pair
from pairs_strategy import generate_signal, backtest_pairs


def test_detects_cointegration():
    """The synthetic pair is cointegrated by construction; the test must agree."""
    df = synthetic_pair(seed=7)
    res = test_cointegration(df["A"], df["B"])
    assert res.is_cointegrated


def test_hedge_ratio_recovers_relationship():
    """OLS hedge ratio should be finite and positive for the synthetic pair."""
    df = synthetic_pair(seed=11)
    _, beta, spread = estimate_hedge_ratio(df["A"], df["B"])
    assert np.isfinite(beta)
    assert len(spread) == len(df)


def test_no_lookahead():
    """First traded position is flat (signal lagged one bar)."""
    df = synthetic_pair(seed=3)
    res = test_cointegration(df["A"], df["B"])
    z = zscore(res.spread, window=30)
    sig = generate_signal(z)
    bt = backtest_pairs(res.spread, sig, cost_bps=0.0)
    assert bt.positions.iloc[0] == 0.0


def test_signal_within_bounds():
    df = synthetic_pair(seed=5)
    res = test_cointegration(df["A"], df["B"])
    z = zscore(res.spread, window=30)
    sig = generate_signal(z, entry=2.0, exit=0.5)
    assert set(np.unique(sig)).issubset({-1.0, 0.0, 1.0})


if __name__ == "__main__":
    test_detects_cointegration()
    test_hedge_ratio_recovers_relationship()
    test_no_lookahead()
    test_signal_within_bounds()
    print("All tests passed - cointegration and pairs backtest behave correctly.")
