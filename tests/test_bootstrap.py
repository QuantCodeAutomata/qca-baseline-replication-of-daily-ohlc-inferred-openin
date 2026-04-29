"""
Tests for src/bootstrap.py — OHLC-consistent bootstrap significance testing.
"""

import numpy as np
import pandas as pd
import pytest

from src.bootstrap import (
    reconstruct_pseudo_ohlc,
    run_bootstrap,
    compute_pvalues,
    attach_pvalues,
)
from src.orb_core import ORBResult, run_orb_analysis, build_bootstrap_tuples


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_ohlc(n: int = 200, seed: int = 2) -> pd.DataFrame:
    """Create a synthetic OHLC DataFrame for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n)
    opens = 50.0 + np.cumsum(rng.normal(0, 0.3, n))
    opens = np.maximum(opens, 5.0)
    closes = opens * np.exp(rng.normal(0.0002, 0.008, n))
    highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=dates,
    )


# ---------------------------------------------------------------------------
# reconstruct_pseudo_ohlc tests
# ---------------------------------------------------------------------------

def test_reconstruct_pseudo_ohlc_shape():
    """Pseudo OHLC should have same number of rows as input tuples."""
    df = make_ohlc(100)
    tuples = build_bootstrap_tuples(df)
    pseudo = reconstruct_pseudo_ohlc(tuples, initial_open=50.0)
    assert len(pseudo) == len(tuples)


def test_reconstruct_pseudo_ohlc_columns():
    """Pseudo OHLC should have open, high, low, close columns."""
    df = make_ohlc(50)
    tuples = build_bootstrap_tuples(df)
    pseudo = reconstruct_pseudo_ohlc(tuples)
    assert set(pseudo.columns) == {"open", "high", "low", "close"}


def test_reconstruct_pseudo_ohlc_consistency():
    """Pseudo OHLC should satisfy H >= max(O,C) and L <= min(O,C)."""
    df = make_ohlc(200)
    tuples = build_bootstrap_tuples(df)
    pseudo = reconstruct_pseudo_ohlc(tuples, initial_open=50.0)
    assert (pseudo["high"] >= pseudo[["open", "close"]].max(axis=1)).all()
    assert (pseudo["low"] <= pseudo[["open", "close"]].min(axis=1)).all()


def test_reconstruct_pseudo_ohlc_positive_prices():
    """All pseudo prices should be positive."""
    df = make_ohlc(100)
    tuples = build_bootstrap_tuples(df)
    pseudo = reconstruct_pseudo_ohlc(tuples, initial_open=100.0)
    assert (pseudo > 0).all().all()


# ---------------------------------------------------------------------------
# run_bootstrap tests
# ---------------------------------------------------------------------------

def test_run_bootstrap_returns_correct_keys():
    """Bootstrap should return distributions for all (alpha, side) pairs."""
    df = make_ohlc(150)
    alphas = [0.10, 0.05]
    boot_dists = run_bootstrap(df, alphas, n_replications=50, seed=0)
    assert len(boot_dists) == 4
    for alpha in alphas:
        assert (alpha, "long") in boot_dists
        assert (alpha, "short") in boot_dists


def test_run_bootstrap_distribution_length():
    """Each bootstrap distribution should have n_replications entries."""
    df = make_ohlc(150)
    n_reps = 100
    boot_dists = run_bootstrap(df, [0.10], n_replications=n_reps, seed=1)
    for dist in boot_dists.values():
        assert len(dist) == n_reps


def test_run_bootstrap_reproducible():
    """Same seed should produce identical bootstrap distributions."""
    df = make_ohlc(150)
    d1 = run_bootstrap(df, [0.10], n_replications=50, seed=42)
    d2 = run_bootstrap(df, [0.10], n_replications=50, seed=42)
    np.testing.assert_array_equal(d1[(0.10, "long")], d2[(0.10, "long")])


def test_run_bootstrap_different_seeds_differ():
    """Different seeds should produce different distributions."""
    df = make_ohlc(150)
    d1 = run_bootstrap(df, [0.10], n_replications=100, seed=0)
    d2 = run_bootstrap(df, [0.10], n_replications=100, seed=99)
    # Very unlikely to be identical
    assert not np.array_equal(d1[(0.10, "long")], d2[(0.10, "long")])


def test_run_bootstrap_with_cost_reduces_mean():
    """Bootstrap with cost adjustment should have lower mean than without."""
    df = make_ohlc(200)
    d_gross = run_bootstrap(df, [0.10], n_replications=200, seed=5, cost_adjustment=0.0)
    d_net = run_bootstrap(df, [0.10], n_replications=200, seed=5, cost_adjustment=0.001)
    # Net mean should be lower than gross mean
    assert d_net[(0.10, "long")].mean() < d_gross[(0.10, "long")].mean()


# ---------------------------------------------------------------------------
# compute_pvalues tests
# ---------------------------------------------------------------------------

def test_compute_pvalues_range():
    """P-values should be in [0, 1]."""
    df = make_ohlc(200)
    _, results = run_orb_analysis(df, [0.10])
    boot_dists = run_bootstrap(df, [0.10], n_replications=100, seed=0)
    pvalues = compute_pvalues(results, boot_dists)
    for pval in pvalues.values():
        if not np.isnan(pval):
            assert 0.0 <= pval <= 1.0


def test_compute_pvalues_zero_triggers_nan():
    """Zero-trigger results should produce NaN p-values."""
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
    boot_dist = np.random.normal(0, 0.001, 100)
    pvalues = compute_pvalues(
        {(0.001, "long"): result},
        {(0.001, "long"): boot_dist},
    )
    assert np.isnan(pvalues[(0.001, "long")])


def test_compute_pvalues_large_observed_stat_small_pvalue():
    """Very large observed statistic should yield near-zero p-value."""
    result = ORBResult(
        alpha=0.10,
        side="long",
        rho_pct=1.0,
        n_triggers=100,
        success_freq=0.7,
        mean_return=5.0,
        mean_return_dec=0.05,  # 5% — very large
        trade_returns=np.full(100, 0.05),
    )
    # Bootstrap distribution centered near 0
    boot_dist = np.random.normal(0, 0.001, 10000)
    pvalues = compute_pvalues(
        {(0.10, "long"): result},
        {(0.10, "long"): boot_dist},
    )
    assert pvalues[(0.10, "long")] < 0.01


def test_compute_pvalues_negative_observed_stat_large_pvalue():
    """Negative observed statistic should yield large p-value (H1: > 0)."""
    result = ORBResult(
        alpha=0.10,
        side="long",
        rho_pct=1.0,
        n_triggers=100,
        success_freq=0.4,
        mean_return=-2.0,
        mean_return_dec=-0.02,  # negative
        trade_returns=np.full(100, -0.02),
    )
    boot_dist = np.random.normal(0, 0.001, 10000)
    pvalues = compute_pvalues(
        {(0.10, "long"): result},
        {(0.10, "long"): boot_dist},
    )
    assert pvalues[(0.10, "long")] > 0.5


# ---------------------------------------------------------------------------
# attach_pvalues tests
# ---------------------------------------------------------------------------

def test_attach_pvalues_updates_results():
    """attach_pvalues should update bootstrap_pvalue field in ORBResult."""
    result = ORBResult(
        alpha=0.10,
        side="long",
        rho_pct=1.0,
        n_triggers=50,
        success_freq=0.6,
        mean_return=0.2,
        mean_return_dec=0.002,
        trade_returns=np.full(50, 0.002),
    )
    results = {(0.10, "long"): result}
    pvalues = {(0.10, "long"): 0.0123}
    attach_pvalues(results, pvalues)
    assert results[(0.10, "long")].bootstrap_pvalue == pytest.approx(0.0123)
