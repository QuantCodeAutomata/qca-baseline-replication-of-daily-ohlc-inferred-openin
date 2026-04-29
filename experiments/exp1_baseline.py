"""
Experiment 1: Baseline Replication of Daily-OHLC-Inferred ORB Profitability
on U.S. Crude Oil Futures.

Reproduces:
  - Table 1: Descriptive statistics of log(C/O) returns
  - Table 2: ORB statistics by sample window, side, and alpha
  - Figure 2: Daily opening price series
  - Figure 3: Average ORB returns vs. alpha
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
from src.utils import (
    compute_descriptive_stats,
    slice_sample,
    sample_windows,
    alpha_grid,
)
from src.visualization import (
    format_table1,
    print_table1,
    format_table2,
    print_table2,
    plot_opening_prices,
    plot_orb_returns_vs_alpha,
    save_tables_to_csv,
    RESULTS_DIR,
)


# Bootstrap replications — paper does not specify; we use 10000 (documented choice)
N_BOOTSTRAP = 10000


def run_exp1(
    df_full: Optional[pd.DataFrame] = None,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run the full Experiment 1 baseline ORB replication.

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
          'table1_rows', 'table2_rows', 'all_results', 'descriptive_stats'.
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

    # -----------------------------------------------------------------------
    # Table 1: Descriptive statistics (full sample)
    # -----------------------------------------------------------------------
    oc_returns_full = np.log(df_full["close"] / df_full["open"])
    desc_stats = compute_descriptive_stats(oc_returns_full)

    if verbose:
        print_table1(desc_stats, "Full Sample")

    table1_rows = [format_table1(desc_stats, "Full Sample").iloc[0].to_dict()]

    # -----------------------------------------------------------------------
    # Figure 2: Daily opening price series
    # -----------------------------------------------------------------------
    plot_opening_prices(df_full, window_label="Full Sample (1983-2011)")

    # -----------------------------------------------------------------------
    # Table 2 + Figure 3: ORB statistics for all windows
    # -----------------------------------------------------------------------
    all_results: dict[str, dict[tuple[float, str], ORBResult]] = {}
    table2_rows: list[dict] = []

    for window in windows:
        label = window["label"]
        start = window["start"]
        end = window["end"]

        df_window = slice_sample(df_full, start, end)
        if df_window.empty:
            print(f"[exp1] Warning: No data for window {label}. Skipping.")
            continue

        if verbose:
            print(f"\n[exp1] Processing window: {label} "
                  f"({len(df_window)} obs, {start} to {end})")

        # Run ORB analysis
        t0 = time.time()
        thresholds, results = run_orb_analysis(df_window, alphas)

        # Run bootstrap
        if verbose:
            print(f"[exp1]   Running bootstrap ({n_bootstrap} reps)...")
        boot_dists = run_bootstrap(
            df_window,
            alphas,
            n_replications=n_bootstrap,
            seed=bootstrap_seed,
            cost_adjustment=0.0,
        )
        pvalues = compute_pvalues(results, boot_dists)
        attach_pvalues(results, pvalues)

        elapsed = time.time() - t0
        if verbose:
            print(f"[exp1]   Done in {elapsed:.1f}s")
            print_table2(results, label)

        all_results[label] = results

        # Collect Table 2 rows
        df_t2 = format_table2(results, label)
        table2_rows.extend(df_t2.to_dict("records"))

    # -----------------------------------------------------------------------
    # Figure 3: Average ORB returns vs. alpha
    # -----------------------------------------------------------------------
    plot_orb_returns_vs_alpha(all_results)

    # -----------------------------------------------------------------------
    # Save CSV tables
    # -----------------------------------------------------------------------
    save_tables_to_csv(table1_rows, table2_rows, [])

    return {
        "table1_rows": table1_rows,
        "table2_rows": table2_rows,
        "all_results": all_results,
        "descriptive_stats": desc_stats,
        "df_full": df_full,
    }


if __name__ == "__main__":
    run_exp1(verbose=True)
