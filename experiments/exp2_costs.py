"""
Experiment 2: Transaction Cost Sensitivity for Inferred ORB Returns.

Evaluates how fixed transaction costs (0.04% one-way, 0.08% round-trip)
affect ORB profitability across all sample windows and alpha values.

Uses the same data, thresholds, and trigger logic as exp_1.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np
import pandas as pd

from src.data_loader import load_ohlc
from src.orb_core import run_orb_analysis, ORBResult
from src.bootstrap import run_bootstrap, compute_pvalues, attach_pvalues
from src.transaction_costs import (
    compute_cost_adjusted_results,
    log_cost_adjustment,
    COST_ROUND_TRIP,
    CostAdjustedResult,
)
from src.utils import slice_sample, sample_windows, alpha_grid
from src.visualization import (
    format_cost_table,
    print_cost_table,
    plot_cost_sensitivity,
    save_tables_to_csv,
    RESULTS_DIR,
)


N_BOOTSTRAP = 10000


def run_exp2(
    df_full: Optional[pd.DataFrame] = None,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run Experiment 2: transaction cost sensitivity analysis.

    Parameters
    ----------
    df_full : pd.DataFrame, optional
        Pre-loaded full-sample OHLC DataFrame. If None, loads from data_loader.
    n_bootstrap : int
        Number of bootstrap replications.
    bootstrap_seed : int
        Random seed for bootstrap.
    verbose : bool
        If True, print progress and tables.

    Returns
    -------
    dict
        Results dictionary with keys:
          'cost_rows', 'all_cost_results'.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    alphas = alpha_grid()
    windows = sample_windows()

    # Load full-sample data
    if df_full is None:
        df_full = load_ohlc(
            ticker="CL",
            start="1983-03-30",
            end="2011-01-26",
        )

    k_roundtrip = log_cost_adjustment(COST_ROUND_TRIP)

    all_cost_results: dict[str, dict[tuple[float, str], CostAdjustedResult]] = {}
    cost_rows: list[dict] = []

    for window in windows:
        label = window["label"]
        start = window["start"]
        end = window["end"]

        df_window = slice_sample(df_full, start, end)
        if df_window.empty:
            print(f"[exp2] Warning: No data for window {label}. Skipping.")
            continue

        if verbose:
            print(f"\n[exp2] Processing window: {label} "
                  f"({len(df_window)} obs, {start} to {end})")

        # Run baseline ORB analysis (same as exp_1)
        t0 = time.time()
        _, results = run_orb_analysis(df_window, alphas)

        # Bootstrap for gross returns
        if verbose:
            print(f"[exp2]   Running gross bootstrap ({n_bootstrap} reps)...")
        boot_dists_gross = run_bootstrap(
            df_window,
            alphas,
            n_replications=n_bootstrap,
            seed=bootstrap_seed,
            cost_adjustment=0.0,
        )
        pvalues_gross = compute_pvalues(results, boot_dists_gross)
        attach_pvalues(results, pvalues_gross)

        # Bootstrap for net (round-trip) returns
        if verbose:
            print(f"[exp2]   Running net bootstrap ({n_bootstrap} reps)...")
        boot_dists_net = run_bootstrap(
            df_window,
            alphas,
            n_replications=n_bootstrap,
            seed=bootstrap_seed + 1,
            cost_adjustment=k_roundtrip,
        )

        # Compute net p-values: compare net bootstrap dist to observed net mean
        # We need net observed results for p-value computation
        net_results: dict[tuple[float, str], ORBResult] = {}
        for key, r in results.items():
            if r.n_triggers > 0 and len(r.trade_returns) > 0:
                net_rets = r.trade_returns - k_roundtrip
                import copy
                net_r = copy.deepcopy(r)
                net_r.trade_returns = net_rets
                net_r.mean_return_dec = float(np.mean(net_rets))
                net_r.mean_return = net_r.mean_return_dec * 100.0
                net_results[key] = net_r
            else:
                net_results[key] = r

        pvalues_net = compute_pvalues(net_results, boot_dists_net)

        # Compute cost-adjusted results
        cost_results = compute_cost_adjusted_results(
            results,
            bootstrap_pvalues_gross=pvalues_gross,
            bootstrap_pvalues_net=pvalues_net,
        )

        elapsed = time.time() - t0
        if verbose:
            print(f"[exp2]   Done in {elapsed:.1f}s")
            print_cost_table(cost_results, label)

        all_cost_results[label] = cost_results

        # Collect rows
        df_ct = format_cost_table(cost_results, label)
        cost_rows.extend(df_ct.to_dict("records"))

    # -----------------------------------------------------------------------
    # Figure: Cost sensitivity
    # -----------------------------------------------------------------------
    plot_cost_sensitivity(all_cost_results)

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    save_tables_to_csv([], [], cost_rows)

    return {
        "cost_rows": cost_rows,
        "all_cost_results": all_cost_results,
    }


if __name__ == "__main__":
    run_exp2(verbose=True)
