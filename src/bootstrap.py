"""
Custom OHLC-consistent bootstrap for ORB significance testing.

Implements the paper's bootstrap null distribution:
  1. Form tuples (R_o, R_h, R_l, R_c) from the observed OHLC series.
  2. Resample tuples independently with replacement.
  3. Reconstruct pseudo OHLC prices from resampled tuples.
  4. Apply the same ORB rule to each pseudo-sample.
  5. Compute bootstrap mean return statistics.
  6. One-sided p-value: p = mean(bar_R* >= bar_R_obs).

Custom implementation — Context7 found no library equivalent (paper methodology).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.orb_core import (
    ORBResult,
    build_bootstrap_tuples,
    compute_trigger_prices,
    detect_triggers,
    compute_trade_returns,
    estimate_thresholds,
)


def reconstruct_pseudo_ohlc(
    tuples: np.ndarray,
    initial_open: float = 100.0,
) -> pd.DataFrame:
    """
    Reconstruct pseudo OHLC prices from resampled bootstrap tuples.

    Anchors the first pseudo open at `initial_open`, then recursively
    generates pseudo opens from sampled R_o, and generates pseudo H, L, C
    from the pseudo open using the sampled deviations.

    Parameters
    ----------
    tuples : np.ndarray
        Shape (n, 4) array of [R_o, R_h, R_l, R_c] tuples.
    initial_open : float
        Anchor value for the first pseudo open price.

    Returns
    -------
    pd.DataFrame
        Pseudo OHLC DataFrame with columns ['open', 'high', 'low', 'close'].
    """
    n = len(tuples)
    r_o = tuples[:, 0]
    r_h = tuples[:, 1]
    r_l = tuples[:, 2]
    r_c = tuples[:, 3]

    # Vectorized reconstruction of pseudo opens via cumulative product:
    # O_t = initial_open * exp(R_o_1 + R_o_2 + ... + R_o_t)
    cum_r_o = np.cumsum(r_o)
    pseudo_opens = initial_open * np.exp(cum_r_o)

    # Reconstruct H, L, C from pseudo open using sampled deviations
    pseudo_highs = pseudo_opens * np.exp(r_h)
    pseudo_lows = pseudo_opens * np.exp(r_l)
    pseudo_closes = pseudo_opens * np.exp(r_c)

    # Enforce OHLC consistency (numerical safety)
    pseudo_highs = np.maximum(pseudo_highs, np.maximum(pseudo_opens, pseudo_closes))
    pseudo_lows = np.minimum(pseudo_lows, np.minimum(pseudo_opens, pseudo_closes))

    return pd.DataFrame(
        {
            "open": pseudo_opens,
            "high": pseudo_highs,
            "low": pseudo_lows,
            "close": pseudo_closes,
        }
    )


def run_bootstrap(
    df: pd.DataFrame,
    alphas: list[float],
    n_replications: int = 10000,
    seed: int = 0,
    cost_adjustment: float = 0.0,
) -> dict[tuple[float, str], np.ndarray]:
    """
    Run the paper's custom OHLC-consistent bootstrap for all (alpha, side) pairs.

    For each replication:
      1. Resample bootstrap tuples with replacement.
      2. Reconstruct pseudo OHLC series.
      3. Apply ORB rule using thresholds estimated from the ORIGINAL sample
         (thresholds are NOT re-estimated inside each bootstrap replication,
         consistent with the paper's ex post calibration approach).
      4. Compute mean sign-adjusted trade return for each (alpha, side).
      5. Optionally subtract cost_adjustment from each trade return.

    Parameters
    ----------
    df : pd.DataFrame
        Original OHLC DataFrame for the analysis window.
    alphas : list of float
        Tail probabilities.
    n_replications : int
        Number of bootstrap replications (paper does not specify; we use 10000).
    seed : int
        Random seed for reproducibility.
    cost_adjustment : float
        Log-return cost to subtract from each triggered trade return (decimal).
        Set to 0.0 for gross (no-cost) bootstrap.

    Returns
    -------
    dict
        Keys are (alpha, side) tuples; values are np.ndarray of shape
        (n_replications,) containing bootstrap mean return statistics.
    """
    rng = np.random.default_rng(seed)

    # Build bootstrap tuples from original data
    boot_tuples = build_bootstrap_tuples(df)
    n_tuples = len(boot_tuples)

    # Estimate thresholds from original sample (fixed across replications)
    oc_returns = np.log(df["close"].values / df["open"].values)
    oc_series = pd.Series(oc_returns)
    thresholds = estimate_thresholds(oc_series, alphas)

    # Pre-compute threshold rho values for fast numpy operations
    # Keys: (alpha, side) → rho (decimal)
    threshold_rhos = {key: t.rho for key, t in thresholds.items()}

    # Pre-allocate storage for bootstrap statistics
    boot_stats: dict[tuple[float, str], np.ndarray] = {
        key: np.zeros(n_replications) for key in thresholds.keys()
    }

    initial_open = float(df["open"].iloc[0])

    for rep in range(n_replications):
        # Resample tuples with replacement
        idx = rng.integers(0, n_tuples, size=n_tuples)
        resampled = boot_tuples[idx]

        # Reconstruct pseudo OHLC using vectorized cumsum
        r_o = resampled[:, 0]
        r_h = resampled[:, 1]
        r_l = resampled[:, 2]
        r_c = resampled[:, 3]

        pseudo_opens = initial_open * np.exp(np.cumsum(r_o))
        pseudo_highs = pseudo_opens * np.exp(r_h)
        pseudo_lows = pseudo_opens * np.exp(r_l)
        pseudo_closes = pseudo_opens * np.exp(r_c)

        # Enforce OHLC consistency
        pseudo_highs = np.maximum(pseudo_highs, np.maximum(pseudo_opens, pseudo_closes))
        pseudo_lows = np.minimum(pseudo_lows, np.minimum(pseudo_opens, pseudo_closes))

        # Apply ORB rule for each (alpha, side) using pure numpy
        for (alpha, side), rho in threshold_rhos.items():
            psi = (1.0 + rho) * pseudo_opens  # threshold prices

            if side == "long":
                trigger_mask = pseudo_highs > psi
                if not trigger_mask.any():
                    boot_stats[(alpha, side)][rep] = 0.0
                    continue
                trade_rets = np.log(pseudo_closes[trigger_mask] / psi[trigger_mask])
            else:  # short
                trigger_mask = pseudo_lows < psi
                if not trigger_mask.any():
                    boot_stats[(alpha, side)][rep] = 0.0
                    continue
                trade_rets = np.log(psi[trigger_mask] / pseudo_closes[trigger_mask])

            boot_stats[(alpha, side)][rep] = float(np.mean(trade_rets)) - cost_adjustment

    return boot_stats


def compute_pvalues(
    observed_results: dict[tuple[float, str], ORBResult],
    bootstrap_distributions: dict[tuple[float, str], np.ndarray],
) -> dict[tuple[float, str], float]:
    """
    Compute one-sided bootstrap p-values.

    H0: expected ORB return = 0
    H1: expected ORB return > 0

    p = mean(bar_R* >= bar_R_obs)

    Parameters
    ----------
    observed_results : dict
        ORBResult objects from the original sample.
    bootstrap_distributions : dict
        Bootstrap mean return arrays from run_bootstrap().

    Returns
    -------
    dict
        Keys are (alpha, side) tuples; values are p-values in [0, 1].
    """
    pvalues: dict[tuple[float, str], float] = {}

    for key, result in observed_results.items():
        if result.n_triggers == 0 or np.isnan(result.mean_return_dec):
            pvalues[key] = np.nan
            continue

        boot_dist = bootstrap_distributions.get(key, np.array([]))
        if len(boot_dist) == 0:
            pvalues[key] = np.nan
            continue

        obs_stat = result.mean_return_dec
        pvalues[key] = float(np.mean(boot_dist >= obs_stat))

    return pvalues


def attach_pvalues(
    results: dict[tuple[float, str], ORBResult],
    pvalues: dict[tuple[float, str], float],
) -> None:
    """
    Attach bootstrap p-values to ORBResult objects in-place.

    Parameters
    ----------
    results : dict
        ORBResult objects to update.
    pvalues : dict
        P-values from compute_pvalues().
    """
    for key, pval in pvalues.items():
        if key in results:
            results[key].bootstrap_pvalue = pval
