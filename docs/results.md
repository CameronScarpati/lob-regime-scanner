# Results

This document summarizes one run of the default pipeline on the synthetic data
from `data/generate_realistic.py`. Every figure below is printed by:

```bash
python scripts/reproduce_results.py
```

The run uses one parameter set, the repository defaults, with no parameter
search. The last 30% of bars is held out of the feature scaler, the VPIN bucket
size, the HMM fit and the choice of restart. The data is a single simulated
instrument over a short window, so nothing here has been validated on real
market data. Read the **Scope and Limitations** section of the README before
reading anything quantitative into these notes.

---

## 1. Model Selection

A BIC/AIC sweep over *K* ∈ {2, 3, 4, 5} states is implemented (`select_model` in
`src/hmm_model.py`). The default pipeline uses **K = 3**, chosen for
interpretability: three states map onto a calm / directional / stressed reading
of the order book. K = 3 is a modeling choice, not a claim that three is optimal
on any particular dataset.

All ten random restarts converge, in 9 to 32 iterations.
They do not all reach the same solution:

- Seven of the ten reach one optimum, with log-likelihood -250385.36.
- One restart, seed 46, reaches a higher training log-likelihood, -250262.89, and
  is the one the pipeline keeps. No other restart finds it. The seven give the
  same label as this one on 98.45% of bars.
- Two restarts stop at worse solutions: seed 43 at -257564.52 and seed 42 at
  -287131.63. Even after their states are renamed to match as well as possible,
  they agree with the selected fit on 92.78% and 57.81% of bars.

---

## 2. Regime Characteristics

After fitting, the three states are sorted by covariance trace (a variance
proxy) and labeled Quiet, Trending, and Toxic. The names are an interpretation;
the order is the only thing the sort guarantees. Means by regime:

| Segment | Regime | Bars | Spread (bps) | 60-bar volatility | OFI | Lag-1 autocorrelation |
|---------|--------|-----:|-------------:|------------------:|----:|----------------------:|
| In-sample | Quiet | 15720 | 0.0255 | 0.000260 | +0.060 | -0.0125 |
| In-sample | Trending | 19481 | 0.0260 | 0.000343 | +0.011 | +0.0018 |
| In-sample | Toxic | 1087 | 0.0269 | 0.001076 | -0.675 | +0.1311 |
| Held-out | Quiet | 0 | | | | |
| Held-out | Trending | 14540 | 0.0265 | 0.000426 | +0.032 | -0.0044 |
| Held-out | Toxic | 1012 | 0.0263 | 0.000473 | +0.293 | +0.0438 |

- **Volatility** rises from Quiet to Trending to Toxic in-sample, and from
  Trending to Toxic held-out.
- **Spread** rises in the same order in-sample and does not widen in Toxic
  held-out. The generator draws the spread from one distribution at every step,
  whatever the volatility.
- **Return autocorrelation** is close to zero in Trending, so that state shows no
  momentum signature. It is positive in Toxic in both segments, so that state
  shows no mean-reversion signature.
- **Quiet** does not appear in the held-out segment at all.

The values depend entirely on the data fed in and say nothing about real markets.

---

## 3. VPIN and Kyle's Lambda by Regime

VPIN (volume-synchronized probability of informed trading) and Kyle's lambda (a
rolling price-impact estimate) are two of the features the model is fitted on.

| Segment | Regime | VPIN | Kyle's lambda |
|---------|--------|-----:|--------------:|
| In-sample | Quiet | 0.3005 | 1.471 |
| In-sample | Trending | 0.3215 | 1.891 |
| In-sample | Toxic | 0.3243 | 5.212 |
| Held-out | Trending | 0.3120 | 2.316 |
| Held-out | Toxic | 0.3234 | 2.462 |

Both are higher in Toxic than in the other states in each segment. Two caveats:

- Snapshot files carry no trades, so VPIN and Kyle's lambda fall back to proxies
  derived from top-of-book quantities rather than true signed trade flow. They
  are coarse. [Methodology](methodology.md) describes what each one measures.
- No claim is made that VPIN leads Toxic transitions.

---

## 4. Regime Transition Dynamics

The fitted transition matrix is strongly diagonal: the per-bar probability of
staying is 0.99974 for Quiet, 0.99955 for Trending and 0.99558 for Toxic.

| Segment | Quiet mean run (s) | Trending mean run (s) | Toxic mean run (s) |
|---------|-------------------:|----------------------:|-------------------:|
| In-sample | 11229 | 5730 | 604 |
| Held-out | none | 1484 | 105 |

Quiet is the most persistent state in-sample. Runs are shorter in the held-out
segment for both states that appear there.

---

## 5. Backtest

A deliberately simple regime-conditional rule is included: while flat, enter on
any Trending bar in the order-flow direction, unless the bar before was Toxic or
a cooldown is running, and flatten on Toxic detection. It is a visualization aid,
not a strategy.

The backtest runs on causally decoded states (filtered, not smoothed; see
methodology Section 2.3), applies next-bar execution, and charges a 5.5 bps fee
plus 0.5 bps slippage per side. PnL is in log-return units:

| Segment | Trades | Gross | Costs | Net | Gross per trade (bps) | Gross t-statistic |
|---------|-------:|------:|------:|----:|----------------------:|------------------:|
| In-sample | 20 | -0.0046 | 0.0240 | -0.0286 | -2.30 | -0.75 |
| Held-out | 31 | +0.0015 | 0.0372 | -0.0357 | +0.48 | +0.23 |

The rule loses money after costs in both segments. Before costs, neither figure
can be told apart from zero at the 5% level, so the positive held-out gross
figure is not evidence of an edge. The held-out result is one split of one short
simulated sample with naive fill assumptions.

---

## 6. HMM vs a Simple Threshold

`compare_threshold_regimes` compares the HMM's regimes with those of a
memoryless threshold classifier. The run above does not include that comparison,
so no result is reported here.

---

## Summary

On this synthetic data the regimes are ordered by volatility in each segment. The
Trending and Toxic labels do not carry the momentum and mean-reversion behavior their
names suggest, the restarts do not all agree, and the trading rule loses money
after costs both in-sample and held-out.

It is a learning project. The mechanics run end to end (feature construction, HMM
fitting, causal filtered decoding, a backtest with costs and an interactive
dashboard), but the regimes have not been validated on real market data and the
numbers should not be read as evidence of a tradeable signal.
