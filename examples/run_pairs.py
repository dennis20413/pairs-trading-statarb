"""
run_pairs.py
============
End-to-end pairs-trading demo: test cointegration, build the z-score signal,
backtest the spread, and report risk-adjusted performance.

Usage:
    python run_pairs.py                                  # synthetic cointegrated pair
    python run_pairs.py --a KO --b PEP --start 2018-01-01 --end 2024-12-31
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from cointegration import test_cointegration, zscore
from data_loader import load_pair, synthetic_pair
from pairs_strategy import generate_signal, backtest_pairs


def sharpe(returns) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * np.sqrt(252)) if sd else 0.0


def max_drawdown(equity) -> float:
    return float((equity / equity.cummax() - 1.0).min())


def main() -> None:
    p = argparse.ArgumentParser(description="Pairs-trading backtest.")
    p.add_argument("--a", help="First ticker.")
    p.add_argument("--b", help="Second ticker.")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--entry", type=float, default=2.0)
    p.add_argument("--exit", type=float, default=0.5)
    p.add_argument("--cost-bps", type=float, default=5.0)
    args = p.parse_args()

    if args.a and args.b:
        df = load_pair(args.a, args.b, args.start, args.end)
        name_a, name_b = args.a, args.b
    else:
        df = synthetic_pair()
        name_a, name_b = "A", "B"

    price_a, price_b = df.iloc[:, 0], df.iloc[:, 1]

    coint = test_cointegration(price_a, price_b)
    print(f"\nPairs trading — {name_a} vs {name_b}  ({len(df)} days)\n")
    print(coint.summary())

    if not coint.is_cointegrated:
        print("\n⚠️  Pair is not cointegrated — strategy not recommended on this pair.")

    z = zscore(coint.spread, window=30)
    signal = generate_signal(z, entry=args.entry, exit=args.exit)
    bt = backtest_pairs(coint.spread, signal, cost_bps=args.cost_bps)

    print("\nBacktest result")
    print(f"  total return : {(bt.equity_curve.iloc[-1] - 1) * 100:6.1f}%")
    print(f"  Sharpe       : {sharpe(bt.returns):6.2f}")
    print(f"  max drawdown : {max_drawdown(bt.equity_curve) * 100:6.1f}%")
    print(f"  trades       : {bt.n_trades}")
    print("\nNote: illustrative, net of costs; not investment advice.")


if __name__ == "__main__":
    main()
