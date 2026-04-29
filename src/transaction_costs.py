"""
Transaction cost sensitivity analysis for ORB trades (exp_2).

Evaluates how fixed transaction costs affect inferred ORB profitability.
Cost assumptions from the paper: 0.04% one-way, 0.08% round-trip.

Custom implementation — Context7 found no library equivalent (paper methodology).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.orb_core import ORBResult


# ---------------------------------------------------------------------------
# Cost scenarios
# ---------------------------------------------------------------------------

# Paper-referenced cost assumptions (in decimal form)
COST_ONE_WAY: float = 0.0004    # 0.04% one-way
COST_ROUND_TRIP: float = 0.0008  # 0.08% round-trip


def log_cost_adjustment(cost_pct_decimal: float) -> float:
    """
    Convert a simple-percentage cost to a log-return cost adjustment.

    For small costs, log(1 + c) ≈ c. We use the exact log form for
    consistency with the log-return framework.

    Parameters
    ----------
    cost_pct_decimal : float
        Cost as a decimal fraction (e.g. 0.0008 for 0.08%).

    Returns
    -------
    float
        Log-return cost adjustment: log(1 + cost_pct_decimal).
    """
    return float(np.log(1.0 + cost_pct_decimal))


# ---------------------------------------------------------------------------
# Cost-adjusted result
# ---------------------------------------------------------------------------

@dataclass
class CostAdjustedResult:
    """
    ORB result with transaction cost adjustments.

    Attributes
    ----------
    alpha : float
        Tail probability.
    side : str
        'long' or 'short'.
    rho_pct : float
        Threshold return in percent.
    n_triggers : int
        Number of triggered trading days.
    gross_mean_return : float
        Gross mean trade return in percent (no costs).
    net_mean_return_oneway : float
        Net mean return after one-way cost (percent).
    net_mean_return_roundtrip : float
        Net mean return after round-trip cost (percent).
    gross_success_freq : float
        Fraction of triggered trades with positive gross return.
    net_success_freq_roundtrip : float
        Fraction of triggered trades with positive net return (round-trip).
    cost_reduction_bps : float
        Reduction in mean return due to round-trip cost, in basis points.
    cost_reduction_pct_of_gross : float
        Reduction as percentage of gross average return.
    bootstrap_pvalue_gross : Optional[float]
        Bootstrap p-value for gross returns.
    bootstrap_pvalue_net_roundtrip : Optional[float]
        Bootstrap p-value for net returns after round-trip cost.
    """
    alpha: float
    side: str
    rho_pct: float
    n_triggers: int
    gross_mean_return: float
    net_mean_return_oneway: float
    net_mean_return_roundtrip: float
    gross_success_freq: float
    net_success_freq_roundtrip: float
    cost_reduction_bps: float
    cost_reduction_pct_of_gross: float
    bootstrap_pvalue_gross: Optional[float] = None
    bootstrap_pvalue_net_roundtrip: Optional[float] = None


def apply_costs(
    orb_result: ORBResult,
    cost_adjustment_dec: float,
) -> np.ndarray:
    """
    Apply a log-return cost adjustment to individual trade returns.

    Parameters
    ----------
    orb_result : ORBResult
        Baseline ORB result with trade_returns array.
    cost_adjustment_dec : float
        Log-return cost to subtract from each trade return (decimal).

    Returns
    -------
    np.ndarray
        Cost-adjusted trade returns (decimal).
    """
    if len(orb_result.trade_returns) == 0:
        return np.array([])
    return orb_result.trade_returns - cost_adjustment_dec


def compute_cost_adjusted_results(
    orb_results: dict[tuple[float, str], ORBResult],
    bootstrap_pvalues_gross: Optional[dict[tuple[float, str], float]] = None,
    bootstrap_pvalues_net: Optional[dict[tuple[float, str], float]] = None,
) -> dict[tuple[float, str], CostAdjustedResult]:
    """
    Compute cost-adjusted ORB statistics for all (alpha, side) combinations.

    Uses the paper's stated cost assumptions:
      - One-way: 0.04% (log-adjusted)
      - Round-trip: 0.08% (log-adjusted)

    Parameters
    ----------
    orb_results : dict
        Baseline ORBResult objects keyed by (alpha, side).
    bootstrap_pvalues_gross : dict, optional
        Bootstrap p-values for gross returns.
    bootstrap_pvalues_net : dict, optional
        Bootstrap p-values for net (round-trip) returns.

    Returns
    -------
    dict
        CostAdjustedResult objects keyed by (alpha, side).
    """
    k_oneway = log_cost_adjustment(COST_ONE_WAY)
    k_roundtrip = log_cost_adjustment(COST_ROUND_TRIP)

    cost_results: dict[tuple[float, str], CostAdjustedResult] = {}

    for key, result in orb_results.items():
        if result.n_triggers == 0 or len(result.trade_returns) == 0:
            cost_results[key] = CostAdjustedResult(
                alpha=result.alpha,
                side=result.side,
                rho_pct=result.rho_pct,
                n_triggers=0,
                gross_mean_return=np.nan,
                net_mean_return_oneway=np.nan,
                net_mean_return_roundtrip=np.nan,
                gross_success_freq=np.nan,
                net_success_freq_roundtrip=np.nan,
                cost_reduction_bps=np.nan,
                cost_reduction_pct_of_gross=np.nan,
            )
            continue

        gross_rets = result.trade_returns
        net_rets_oneway = apply_costs(result, k_oneway)
        net_rets_roundtrip = apply_costs(result, k_roundtrip)

        gross_mean = float(np.mean(gross_rets)) * 100.0
        net_mean_ow = float(np.mean(net_rets_oneway)) * 100.0
        net_mean_rt = float(np.mean(net_rets_roundtrip)) * 100.0

        gross_freq = float(np.mean(gross_rets > 0))
        net_freq_rt = float(np.mean(net_rets_roundtrip > 0))

        # Cost reduction in basis points (1 bps = 0.01%)
        cost_reduction_bps = (gross_mean - net_mean_rt) * 100.0  # pct -> bps

        # Cost reduction as % of gross
        if abs(gross_mean) > 1e-10:
            cost_reduction_pct = (gross_mean - net_mean_rt) / abs(gross_mean) * 100.0
        else:
            cost_reduction_pct = np.nan

        cost_results[key] = CostAdjustedResult(
            alpha=result.alpha,
            side=result.side,
            rho_pct=result.rho_pct,
            n_triggers=result.n_triggers,
            gross_mean_return=gross_mean,
            net_mean_return_oneway=net_mean_ow,
            net_mean_return_roundtrip=net_mean_rt,
            gross_success_freq=gross_freq,
            net_success_freq_roundtrip=net_freq_rt,
            cost_reduction_bps=cost_reduction_bps,
            cost_reduction_pct_of_gross=cost_reduction_pct,
            bootstrap_pvalue_gross=(
                bootstrap_pvalues_gross.get(key) if bootstrap_pvalues_gross else None
            ),
            bootstrap_pvalue_net_roundtrip=(
                bootstrap_pvalues_net.get(key) if bootstrap_pvalues_net else None
            ),
        )

    return cost_results
