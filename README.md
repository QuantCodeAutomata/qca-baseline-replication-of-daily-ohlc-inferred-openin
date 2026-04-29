# ORB Replication: Daily-OHLC-Inferred Opening Range Breakout on U.S. Crude Oil Futures

Replication of Opening Range Breakout (ORB) profitability using daily OHLC data
for a continuous U.S. crude oil futures series.

## Experiments

### Experiment 1: Baseline ORB Replication
- Infers long/short ORB trades from daily OHLC data
- Computes same-day log returns from threshold entry to close
- Assesses significance with a custom OHLC-consistent bootstrap (10,000 reps)
- Reproduces Table 1 (descriptives), Table 2 (ORB stats), Figure 2 (prices), Figure 3 (returns vs. alpha)

### Experiment 2: Transaction Cost Sensitivity
- Evaluates 0.04% one-way and 0.08% round-trip cost impact
- Applies log-return cost adjustment to each triggered trade
- Runs bootstrap with cost deduction inside each replication

## Methodology

- **Threshold returns**: `rho_L = mu + sigma * z(1-alpha)`, `rho_S = mu + sigma * z(alpha)`
- **Threshold prices**: `psi_u = (1 + rho_L) * O_t`, `psi_l = (1 + rho_S) * O_t`
- **Triggers**: strict inequalities `H_t > psi_u` (long), `L_t < psi_l` (short)
- **Trade returns**: `R_long = log(C/psi_u)`, `R_short_adj = log(psi_l/C)`
- **Bootstrap**: resample `(R_o, R_h, R_l, R_c)` tuples; 10,000 replications

## Sample Windows
| Window | Start | End |
|--------|-------|-----|
| Full Sample | 1983-03-30 | 2011-01-26 |
| Sub1 | 1983-03-30 | 1992-06-29 |
| Sub2 | 1992-06-30 | 2001-10-11 |
| Sub3 | 2001-10-12 | 2011-01-26 |

## Setup

```bash
pip install -r requirements.txt
```

Set your massive API key:
```bash
export MASSIVE_TOKEN=your_api_key_here
```

## Running

```bash
# Run all experiments
python main.py

# Run tests
pytest tests/ -v
```

## Results

All results are saved to `results/`:
- `RESULTS.md`: Full metrics and tables
- `table1_descriptive_stats.csv`: Table 1
- `table2_orb_statistics.csv`: Table 2
- `table_cost_sensitivity.csv`: Exp 2 cost table
- `figure2_opening_prices.png`: Figure 2 analogue
- `figure3_orb_returns_vs_alpha.png`: Figure 3 analogue
- `figure_cost_sensitivity.png`: Cost sensitivity figure

## Data

Primary: massive API (Polygon.io-compatible) for continuous crude oil futures (CL).
Fallback: Synthetic OHLC calibrated to paper's full-sample statistics when API unavailable.

Set `MASSIVE_TOKEN` environment variable for live data access.

## Validation Targets (Full Sample)

**Table 1**: Obs=6976, Mean=0.02%, Std=0.72%, Min=-6.06%, Max=9.90%, Skew=0.16, Kurt=10.26, JB=30668

**Table 2 (alpha=10%)**:
- Long: rho=0.9388%, N=738, freq=0.6057, avg=0.2019%, p=0.0000
- Short: rho=-0.9013%, N=826, freq=0.5424, avg=0.1439%, p=0.0000
