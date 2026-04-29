# Repository: ORB Baseline Replication — Crude Oil Futures

## Project Overview
Replication of Opening Range Breakout (ORB) profitability on U.S. crude oil futures
using daily OHLC data. Implements two experiments:
- **exp_1**: Baseline ORB replication (Table 1, Table 2, Figure 2, Figure 3)
- **exp_2**: Transaction-cost sensitivity extension

## Repository Structure
```
src/
  data_loader.py       # massive API data fetching + synthetic fallback
  orb_core.py          # Core ORB logic: thresholds, triggers, trade returns
  bootstrap.py         # Custom OHLC-consistent bootstrap (10000 reps)
  transaction_costs.py # Cost-adjusted returns for exp_2
  visualization.py     # All plots and formatted tables
  utils.py             # OHLC validation, descriptive stats helpers
experiments/
  exp1_baseline.py     # Full exp_1 runner
  exp2_costs.py        # Full exp_2 runner
tests/                 # pytest test suite
results/               # Output tables, figures, RESULTS.md
main.py                # Entry point: runs both experiments
```

## Key Methodology Notes
- **Threshold returns**: rho_L = mu + sigma * z(1-alpha), rho_S = mu + sigma * z(alpha)
- **Threshold prices**: psi_u = (1 + rho_L) * O_t, psi_l = (1 + rho_S) * O_t
- **Triggers**: strict inequalities H_t > psi_u (long), L_t < psi_l (short)
- **Trade returns**: R_long = log(C/psi_u), R_short_adj = log(psi_l/C)
- **Bootstrap**: resample (R_o, R_h, R_l, R_c) tuples with replacement; 10000 reps
- **Moments**: estimated ex post over the same analysis window (not rolling)
- **Alpha grid**: {10%, 5%, 1%, 0.5%, 0.1%}

## Sample Windows
- Full: 1983-03-30 to 2011-01-26 (~6976 obs)
- Sub1: 1983-03-30 to 1992-06-29
- Sub2: 1992-06-30 to 2001-10-11
- Sub3: 2001-10-12 to 2011-01-26

## Data
- Ticker: continuous crude oil futures (CL) via massive API
- Fallback: synthetic OHLC matching paper's statistical properties
- MASSIVE_TOKEN env var required for live data

## Libraries Used
- scipy.stats: normal quantiles, Jarque-Bera test (Context7 confirmed)
- numpy/pandas: all numerical operations
- matplotlib/seaborn: visualizations
- Custom: ORB logic, bootstrap (Context7 found no library equivalent)

## Validation Targets (Full Sample)
- Table 1: Obs=6976, Mean=0.02%, Std=0.72%, Min=-6.06%, Max=9.90%, Skew=0.16, Kurt=10.26, JB=30668
- Table 2 (alpha=10%): long rho=0.9388%, N=738, freq=0.6057, avg=0.2019%, p=0.0000
