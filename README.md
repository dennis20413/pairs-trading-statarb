# Pairs Trading — Statistical Arbitrage

A market-neutral **statistical arbitrage** strategy built on **cointegration**.
The project tests whether two assets share a long-run equilibrium, estimates the
hedge ratio, trades the mean-reverting spread on a rolling z-score, and evaluates
the result with risk-adjusted metrics.

This is the statistically richest strategy type for a quant analyst: it rests
directly on regression, stationarity testing, and residual analysis.

> ⚠️ Academic / personal research project. Not investment advice.

---

## 🧠 Method

1. **Hedge ratio** — regress `P_a` on `P_b` by OLS to get `beta` and the spread
   `P_a − (alpha + beta·P_b)`.
2. **Cointegration test** — Engle-Granger: run the regression, then ADF-test the
   spread for stationarity. A stationary spread means the pair mean-reverts.
3. **Signal** — convert the spread to a rolling **z-score**; go long the spread
   when `z < −entry`, short when `z > +entry`, flat when `|z| < exit`.
4. **Backtest** — additive, market-neutral P&L sized to a fixed risk budget per
   spread standard deviation, net of transaction costs, with a one-bar lag.

## 📊 Example output (synthetic cointegrated pair)

```
hedge ratio beta = 0.9856
ADF p-value      = 0.0001       -> COINTEGRATED (5% level)

total return : 19.6%
Sharpe       : 1.44
max drawdown : -2.9%
trades       : 44
```

## 🛡️ Why it's credible

- **Cointegration is tested, not assumed.** If the ADF test fails, the tool says
  the pair is not tradable rather than forcing a strategy onto it.
- **No look-ahead bias** — the signal is lagged one bar (unit-tested).
- **Transaction costs** charged on every position change.
- **Additive market-neutral P&L** — avoids the false blow-ups of naive
  return-compounding on a long/short spread.

## ⚙️ Install & run

```bash
pip install -r requirements.txt

# Synthetic cointegrated pair (no network)
python examples/run_pairs.py

# Real pair, e.g. Coca-Cola vs Pepsi
python examples/run_pairs.py --a KO --b PEP --start 2018-01-01 --end 2024-12-31
```

```python
from cointegration import test_cointegration, zscore
from pairs_strategy import generate_signal, backtest_pairs

coint = test_cointegration(price_a, price_b)
print(coint.summary())

z = zscore(coint.spread, window=30)
signal = generate_signal(z, entry=2.0, exit=0.5)
result = backtest_pairs(coint.spread, signal, cost_bps=5.0)
```

## ✅ Validation

```bash
python tests/test_pairs.py
```

Confirms the cointegration test detects a known cointegrated pair, the hedge
ratio is well-formed, the backtest has no look-ahead, and signals stay in
{−1, 0, +1}.

## 🗂️ Project layout

```
src/
  cointegration.py    # hedge ratio, Engle-Granger / ADF test, z-score
  pairs_strategy.py   # z-score signal + market-neutral backtest
  data_loader.py      # Yahoo! Finance + synthetic cointegrated pair
examples/
  run_pairs.py        # end-to-end demo
tests/
  test_pairs.py       # statistical + backtest sanity checks
```

## 🔭 Roadmap
- [ ] Rolling/Kalman-filter hedge ratio instead of static OLS
- [ ] Half-life of mean reversion (Ornstein-Uhlenbeck) for holding-period sizing
- [ ] Automated pair screening across a universe by cointegration p-value

---
**Author:** Dennis Chen (陳雲皓) · [LinkedIn](https://linkedin.com/in/dennischen2507) · [GitHub](https://github.com/dennis20413)
