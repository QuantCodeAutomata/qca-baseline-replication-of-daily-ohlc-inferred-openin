"""
Tests for src/transaction_costs.py — cost-adjusted ORB returns.
"""

import numpy as np
import pandas as pd
import pytest

from src.transaction_costs import (
    log_cost_adjustment,
    apply_costs,
    compute_cost_adjusted_results,
    COST_ONE_WAY,
    COST_ROUND_TRIP,
    CostAdjustedResult,
)
from src.orb_core import ORBResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_orb_result(
    alpha: float = 0.10,
    side: str = "long",
    n: int = 100,
    mean_ret_dec: float = 0.002,
    seed: int = 0,
) -> ORBResult:
    """Create a synthetic ORBResult for testing."""
    rng = np.random.default_rng(seed)
    trade_returns = rng.normal(mean_ret_dec, 0.005, n)
    return ORBResult(
        alpha=alpha,
        side=side,
        rho_pct=1.0,
        n_triggers=n,
        success_freq=float(np.mean(trade_returns > 0)),
        mean_return=float(np.mean(trade_returns)) * 100.0,
        mean_return_dec=float(np.mean(trade_returns)),
        trade_returns=trade_returns,
    )


# ---------------------------------------------------------------------------
# log_cost_adjustment tests
# ---------------------------------------------------------------------------

def test_log_cost_adjustment_positive():
    """Log cost adjustment should be positive for positive cost."""
    k = log_cost_adjustment(0.0008)
    assert k > 0


def test_log_cost_adjustment_small_approx():
    """For small costs, log(1+c) ≈ c."""
    c = 0.0008
    k = log_cost_adjustment(c)
    assert abs(k - c) < 1e-6


def test_log_cost_adjustment_zero():
    """Zero cost should give zero adjustment."""
    k = log_cost_adjustment(0.0)
    assert k == 0.0


def test_log_cost_adjustment_paper_values():
    """Paper's stated costs should produce expected adjustments."""
    k_ow = log_cost_adjustment(COST_ONE_WAY)
    k_rt = log_cost_adjustment(COST_ROUND_TRIP)
    assert abs(k_ow - np.log(1.0004)) < 1e-12
    assert abs(k_rt - np.log(1.0008)) < 1e-12
    # Round-trip should be approximately twice one-way
    assert abs(k_rt - 2 * k_ow) < 1e-5


# ---------------------------------------------------------------------------
# apply_costs tests
# ---------------------------------------------------------------------------

def test_apply_costs_reduces_returns():
    """Cost adjustment should reduce all trade returns."""
    result = make_orb_result(n=50, mean_ret_dec=0.003)
    k = log_cost_adjustment(COST_ROUND_TRIP)
    net_rets = apply_costs(result, k)
    np.testing.assert_allclose(net_rets, result.trade_returns - k)


def test_apply_costs_empty_returns():
    """Empty trade returns should return empty array."""
    result = ORBResult(
        alpha=0.001,
        side="long",
        rho_pct=5.0,
        n_triggers=0,
        success_freq=np.nan,
        mean_return=np.nan,
        mean_return_dec=np.nan,
        trade_returns=np.array([]),
    )
    net_rets = apply_costs(result, 0.001)
    assert len(net_rets) == 0


def test_apply_costs_zero_cost_unchanged():
    """Zero cost should leave returns unchanged."""
    result = make_orb_result(n=50)
    net_rets = apply_costs(result, 0.0)
    np.testing.assert_array_equal(net_rets, result.trade_returns)


# ---------------------------------------------------------------------------
# compute_cost_adjusted_results tests
# ---------------------------------------------------------------------------

def test_compute_cost_adjusted_results_keys():
    """Should return results for all input keys."""
    results = {
        (0.10, "long"): make_orb_result(0.10, "long"),
        (0.10, "short"): make_orb_result(0.10, "short"),
        (0.05, "long"): make_orb_result(0.05, "long"),
    }
    cost_results = compute_cost_adjusted_results(results)
    assert set(cost_results.keys()) == set(results.keys())


def test_compute_cost_adjusted_net_less_than_gross():
    """Net return should be less than gross return."""
    results = {(0.10, "long"): make_orb_result(0.10, "long", mean_ret_dec=0.003)}
    cost_results = compute_cost_adjusted_results(results)
    r = cost_results[(0.10, "long")]
    assert r.net_mean_return_roundtrip < r.gross_mean_return


def test_compute_cost_adjusted_oneway_less_than_gross():
    """One-way net return should be less than gross but more than round-trip."""
    results = {(0.10, "long"): make_orb_result(0.10, "long", mean_ret_dec=0.003)}
    cost_results = compute_cost_adjusted_results(results)
    r = cost_results[(0.10, "long")]
    assert r.net_mean_return_roundtrip < r.net_mean_return_oneway < r.gross_mean_return


def test_compute_cost_adjusted_reduction_bps_positive():
    """Cost reduction in bps should be positive for positive gross returns."""
    results = {(0.10, "long"): make_orb_result(0.10, "long", mean_ret_dec=0.003)}
    cost_results = compute_cost_adjusted_results(results)
    r = cost_results[(0.10, "long")]
    assert r.cost_reduction_bps > 0


def test_compute_cost_adjusted_zero_triggers():
    """Zero-trigger results should produce NaN cost metrics."""
    result = ORBResult(
        alpha=0.001,
        side="long",
        rho_pct=5.0,
        n_triggers=0,
        success_freq=np.nan,
        mean_return=np.nan,
        mean_return_dec=np.nan,
        trade_returns=np.array([]),
    )
    cost_results = compute_cost_adjusted_results({(0.001, "long"): result})
    r = cost_results[(0.001, "long")]
    assert np.isnan(r.gross_mean_return)
    assert np.isnan(r.net_mean_return_roundtrip)


def test_compute_cost_adjusted_net_success_freq_range():
    """Net success frequency should be in [0, 1]."""
    results = {(0.10, "long"): make_orb_result(0.10, "long", n=200)}
    cost_results = compute_cost_adjusted_results(results)
    r = cost_results[(0.10, "long")]
    assert 0.0 <= r.net_success_freq_roundtrip <= 1.0


def test_compute_cost_adjusted_with_pvalues():
    """Bootstrap p-values should be attached when provided."""
    results = {(0.10, "long"): make_orb_result(0.10, "long")}
    pvalues_gross = {(0.10, "long"): 0.0050}
    pvalues_net = {(0.10, "long"): 0.0120}
    cost_results = compute_cost_adjusted_results(
        results,
        bootstrap_pvalues_gross=pvalues_gross,
        bootstrap_pvalues_net=pvalues_net,
    )
    r = cost_results[(0.10, "long")]
    assert r.bootstrap_pvalue_gross == pytest.approx(0.0050)
    assert r.bootstrap_pvalue_net_roundtrip == pytest.approx(0.0120)


# ---------------------------------------------------------------------------
# Paper constant tests
# ---------------------------------------------------------------------------

def test_paper_cost_constants():
    """Paper-stated cost constants should match expected values."""
    assert COST_ONE_WAY == pytest.approx(0.0004)
    assert COST_ROUND_TRIP == pytest.approx(0.0008)
    assert COST_ROUND_TRIP == pytest.approx(2 * COST_ONE_WAY)
