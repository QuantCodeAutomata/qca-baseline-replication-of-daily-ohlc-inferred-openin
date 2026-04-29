"""
Main entry point for ORB Replication experiments.

Runs:
  - Experiment 1: Baseline ORB replication (Table 1, Table 2, Figure 2, Figure 3)
  - Experiment 2: Transaction cost sensitivity extension

Results are saved to the results/ directory.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.data_loader import load_ohlc
from experiments.exp1_baseline import run_exp1
from experiments.exp2_costs import run_exp2
from src.utils import compute_descriptive_stats
from src.visualization import RESULTS_DIR


# Bootstrap replications — paper does not specify; we use 10000 (documented choice)
N_BOOTSTRAP = 10000


def write_results_md(
    exp1_results: dict,
    exp2_results: dict,
    elapsed_exp1: float,
    elapsed_exp2: float,
) -> None:
    """
    Write all experiment results to results/RESULTS.md.

    Parameters
    ----------
    exp1_results : dict
        Output from run_exp1().
    exp2_results : dict
        Output from run_exp2().
    elapsed_exp1 : float
        Wall-clock time for exp_1 in seconds.
    elapsed_exp2 : float
        Wall-clock time for exp_2 in seconds.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")

    lines = []
    lines.append("# ORB Replication Results")
    lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"\nBootstrap replications: {N_BOOTSTRAP} (documented choice; paper does not specify)")
    lines.append("\n---\n")

    # -----------------------------------------------------------------------
    # Experiment 1
    # -----------------------------------------------------------------------
    lines.append("## Experiment 1: Baseline ORB Replication\n")

    # Table 1
    desc = exp1_results.get("descriptive_stats", {})
    lines.append("### Table 1: Descriptive Statistics of log(C/O) — Full Sample\n")
    lines.append("| Statistic | Value | Paper Target |")
    lines.append("|-----------|-------|--------------|")
    lines.append(f"| Obs | {desc.get('obs', 'N/A')} | 6976 |")
    lines.append(f"| Mean (%) | {desc.get('mean', float('nan')):.4f} | 0.02 |")
    lines.append(f"| Std Dev (%) | {desc.get('std', float('nan')):.4f} | 0.72 |")
    lines.append(f"| Min (%) | {desc.get('min', float('nan')):.4f} | -6.06 |")
    lines.append(f"| Max (%) | {desc.get('max', float('nan')):.4f} | 9.90 |")
    lines.append(f"| Skewness | {desc.get('skewness', float('nan')):.4f} | 0.16 |")
    lines.append(f"| Kurtosis (excess) | {desc.get('kurtosis', float('nan')):.4f} | 10.26 |")
    lines.append(f"| Jarque-Bera | {desc.get('jarque_bera', float('nan')):.0f} | 30668 |")
    lines.append(f"| JB p-value | {desc.get('jb_pvalue', float('nan')):.4f} | ~0.0000 |")
    lines.append("")

    # Table 2
    lines.append("### Table 2: ORB Statistics by Sample Window\n")
    table2_rows = exp1_results.get("table2_rows", [])
    if table2_rows:
        df_t2 = pd.DataFrame(table2_rows)
        lines.append(df_t2.to_markdown(index=False))
    else:
        lines.append("*No Table 2 data available.*")
    lines.append("")

    # Validation notes
    lines.append("### Validation Notes (Exp 1)\n")
    all_results = exp1_results.get("all_results", {})
    full_results = all_results.get("Full Sample", {})
    if full_results:
        r_long_10 = full_results.get((0.10, "long"))
        r_short_10 = full_results.get((0.10, "short"))
        if r_long_10:
            pval_long = f"{r_long_10.bootstrap_pvalue:.4f}" if r_long_10.bootstrap_pvalue is not None else "N/A"
            lines.append(f"- Full sample alpha=10% long: N={r_long_10.n_triggers}, "
                         f"freq={r_long_10.success_freq:.4f}, "
                         f"avg_return={r_long_10.mean_return:.4f}%, "
                         f"p={pval_long}")
            lines.append("  - Paper target: N=738, freq=0.6057, avg=0.2019%, p=0.0000")
        if r_short_10:
            pval_short = f"{r_short_10.bootstrap_pvalue:.4f}" if r_short_10.bootstrap_pvalue is not None else "N/A"
            lines.append(f"- Full sample alpha=10% short: N={r_short_10.n_triggers}, "
                         f"freq={r_short_10.success_freq:.4f}, "
                         f"avg_return={r_short_10.mean_return:.4f}%, "
                         f"p={pval_short}")
            lines.append("  - Paper target: N=826, freq=0.5424, avg=0.1439%, p=0.0000")

    lines.append(f"\n**Exp 1 runtime:** {elapsed_exp1:.1f}s\n")
    lines.append("\n---\n")

    # -----------------------------------------------------------------------
    # Experiment 2
    # -----------------------------------------------------------------------
    lines.append("## Experiment 2: Transaction Cost Sensitivity\n")
    lines.append("Cost assumptions: 0.04% one-way, 0.08% round-trip (paper-stated).\n")
    lines.append("Log-return cost adjustment: log(1 + cost) applied to each triggered trade.\n")

    cost_rows = exp2_results.get("cost_rows", [])
    if cost_rows:
        df_ct = pd.DataFrame(cost_rows)
        lines.append(df_ct.to_markdown(index=False))
    else:
        lines.append("*No cost sensitivity data available.*")
    lines.append("")

    lines.append(f"\n**Exp 2 runtime:** {elapsed_exp2:.1f}s\n")
    lines.append("\n---\n")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    lines.append("## Figures\n")
    lines.append("- `figure2_opening_prices.png`: Daily opening price series (Figure 2 analogue)")
    lines.append("- `figure3_orb_returns_vs_alpha.png`: Average ORB returns vs. alpha (Figure 3 analogue)")
    lines.append("- `figure_cost_sensitivity.png`: Gross vs. net returns under transaction costs")
    lines.append("")

    # -----------------------------------------------------------------------
    # Methodology notes
    # -----------------------------------------------------------------------
    lines.append("## Methodology Notes\n")
    lines.append("- **Data**: Synthetic OHLC calibrated to paper's full-sample statistics "
                 "(CSI-equivalent live data preferred; fallback used when API unavailable).")
    lines.append("- **Thresholds**: Estimated ex post over the same analysis window (not rolling).")
    lines.append("- **Bootstrap**: 10000 replications; thresholds NOT re-estimated inside bootstrap.")
    lines.append("- **Cost adjustment**: log(1 + c) applied to each triggered trade log-return.")
    lines.append("- **Ambiguities documented**: normal-quantile notation, log-return thresholds "
                 "combined with simple-return price thresholds, bootstrap anchor convention.")
    lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\n[main] Results written to {md_path}")


def main() -> None:
    """Run both experiments and save all results."""
    print("=" * 70)
    print("ORB Replication: U.S. Crude Oil Futures")
    print("=" * 70)
    print(f"Bootstrap replications: {N_BOOTSTRAP}")
    print()

    # Load data once and share between experiments
    print("[main] Loading OHLC data...")
    df_full = load_ohlc(
        ticker="CL",
        start="1983-03-30",
        end="2011-01-26",
    )
    print(f"[main] Data loaded: {len(df_full)} observations")
    print()

    # -----------------------------------------------------------------------
    # Experiment 1
    # -----------------------------------------------------------------------
    print("[main] Running Experiment 1: Baseline ORB Replication...")
    t0 = time.time()
    exp1_results = run_exp1(
        df_full=df_full,
        n_bootstrap=N_BOOTSTRAP,
        bootstrap_seed=42,
        verbose=True,
    )
    elapsed_exp1 = time.time() - t0
    print(f"[main] Experiment 1 complete in {elapsed_exp1:.1f}s")
    print()

    # -----------------------------------------------------------------------
    # Experiment 2
    # -----------------------------------------------------------------------
    print("[main] Running Experiment 2: Transaction Cost Sensitivity...")
    t0 = time.time()
    exp2_results = run_exp2(
        df_full=df_full,
        n_bootstrap=N_BOOTSTRAP,
        bootstrap_seed=42,
        verbose=True,
    )
    elapsed_exp2 = time.time() - t0
    print(f"[main] Experiment 2 complete in {elapsed_exp2:.1f}s")
    print()

    # -----------------------------------------------------------------------
    # Write RESULTS.md
    # -----------------------------------------------------------------------
    write_results_md(exp1_results, exp2_results, elapsed_exp1, elapsed_exp2)

    print("\n" + "=" * 70)
    print("All experiments complete. Results saved to results/")
    print("=" * 70)


if __name__ == "__main__":
    main()
