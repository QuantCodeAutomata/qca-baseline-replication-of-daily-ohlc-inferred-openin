"""
Tests for src/orb_core.py — ORB threshold estimation, trigger detection,
trade return computation, and aggregation.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.orb_core import (
    estimate_thresholds,
    compute_trigger_prices,
    detect_triggers,
    compute_trade_returns,
    run_orb_analysis,
    build_bootstrap_tuples,
    ORBThreshold,
    ORBResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_ohlc(n: int = 200, seed: int = 1) -> pd.DataFrame:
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
# estimate_thresholds tests
# ---------------------------------------------------------------------------

def test_estimate_thresholds_returns_correct_keys():
    """Should return keys for all (alpha, side) combinations."""
    df = make_ohlc(100)
    oc_returns = pd.Series(np.log(df["close"] / df["open"]))
    alphas = [0.10, 0.05, 0.01]
    thresholds = estimate_thresholds(oc_returns, alphas)
    assert len(thresholds) == len(alphas) * 2
    for alpha in alphas:
        assert (alpha, "long") in thresholds
        assert (alpha, "short") in thresholds


def test_estimate_thresholds_long_positive_short_negative():
    """Long threshold should be positive (upper tail), short negative (lower tail)."""
    df = make_ohlc(500)
    oc_returns = pd.Series(np.log(df["close"] / df["open"]))
    thresholds = estimate_thresholds(oc_returns, [0.10])
    # For typical returns near zero, long rho > 0 and short rho < 0
    assert thresholds[(0.10, "long")].rho > thresholds[(0.10, "short")].rho


def test_estimate_thresholds_smaller_alpha_more_extreme():
    """Smaller alpha should produce more extreme (larger magnitude) thresholds."""
    df = make_ohlc(500)
    oc_returns = pd.Series(np.log(df["close"] / df["open"]))
    thresholds = estimate_thresholds(oc_returns, [0.10, 0.01])
    # Long: smaller alpha → higher threshold
    assert thresholds[(0.01, "long")].rho > thresholds[(0.10, "long")].rho
    # Short: smaller alpha → lower (more negative) threshold
    assert thresholds[(0.01, "short")].rho < thresholds[(0.10, "short")].rho


def test_estimate_thresholds_pct_form():
    """rho_pct should equal rho * 100."""
    df = make_ohlc(100)
    oc_returns = pd.Series(np.log(df["close"] / df["open"]))
    thresholds = estimate_thresholds(oc_returns, [0.05])
    t = thresholds[(0.05, "long")]
    assert abs(t.rho_pct - t.rho * 100.0) < 1e-10


def test_estimate_thresholds_formula_correctness():
    """Verify threshold formula: rho_L = mu + sigma * z(1-alpha)."""
    returns = pd.Series(np.random.normal(0.0002, 0.008, 1000))
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    alpha = 0.05
    expected_rho_long = mu + sigma * stats.norm.ppf(1 - alpha)
    thresholds = estimate_thresholds(returns, [alpha])
    assert abs(thresholds[(alpha, "long")].rho - expected_rho_long) < 1e-12


# ---------------------------------------------------------------------------
# compute_trigger_prices tests
# ---------------------------------------------------------------------------

def test_trigger_prices_long_above_open():
    """Long threshold price should be above open for positive rho."""
    df = make_ohlc(50)
    threshold = ORBThreshold(alpha=0.10, side="long", rho=0.01, rho_pct=1.0)
    psi = compute_trigger_prices(df, threshold)
    assert (psi > df["open"]).all()


def test_trigger_prices_short_below_open():
    """Short threshold price should be below open for negative rho."""
    df = make_ohlc(50)
    threshold = ORBThreshold(alpha=0.10, side="short", rho=-0.01, rho_pct=-1.0)
    psi = compute_trigger_prices(df, threshold)
    assert (psi < df["open"]).all()


def test_trigger_prices_formula():
    """Verify: psi = (1 + rho) * open."""
    df = make_ohlc(10)
    rho = 0.009388
    threshold = ORBThreshold(alpha=0.10, side="long", rho=rho, rho_pct=rho * 100)
    psi = compute_trigger_prices(df, threshold)
    expected = (1.0 + rho) * df["open"]
    np.testing.assert_allclose(psi.values, expected.values, rtol=1e-12)


# ---------------------------------------------------------------------------
# detect_triggers tests
# ---------------------------------------------------------------------------

def test_detect_triggers_long_strict_inequality():
    """Long trigger requires H_t > psi_u (strict)."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [101.0],
        "low": [99.0],
        "close": [100.5],
    })
    # psi_u = 101.0 exactly → no trigger (strict inequality)
    psi = pd.Series([101.0])
    triggers = detect_triggers(df, psi, "long")
    assert not triggers.iloc[0]

    # psi_u = 100.9 → trigger (H=101 > 100.9)
    psi2 = pd.Series([100.9])
    triggers2 = detect_triggers(df, psi2, "long")
    assert triggers2.iloc[0]


def test_detect_triggers_short_strict_inequality():
    """Short trigger requires L_t < psi_l (strict)."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [101.0],
        "low": [99.0],
        "close": [100.5],
    })
    # psi_l = 99.0 exactly → no trigger
    psi = pd.Series([99.0])
    triggers = detect_triggers(df, psi, "short")
    assert not triggers.iloc[0]

    # psi_l = 99.1 → trigger (L=99 < 99.1)
    psi2 = pd.Series([99.1])
    triggers2 = detect_triggers(df, psi2, "short")
    assert triggers2.iloc[0]


def test_detect_triggers_invalid_side():
    """Invalid side should raise ValueError."""
    df = make_ohlc(10)
    psi = pd.Series(np.ones(10) * 50.0)
    with pytest.raises(ValueError):
        detect_triggers(df, psi, "both")


# ---------------------------------------------------------------------------
# compute_trade_returns tests
# ---------------------------------------------------------------------------

def test_long_trade_return_positive_when_close_above_threshold():
    """Long trade return should be positive when close > threshold."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [105.0],
        "low": [99.0],
        "close": [104.0],
    })
    psi = pd.Series([102.0])
    triggers = pd.Series([True])
    rets = compute_trade_returns(df, psi, triggers, "long")
    assert float(rets.iloc[0]) > 0


def test_short_trade_return_positive_when_close_below_threshold():
    """Short sign-adjusted return should be positive when close < threshold."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [101.0],
        "low": [95.0],
        "close": [96.0],
    })
    psi = pd.Series([98.0])
    triggers = pd.Series([True])
    rets = compute_trade_returns(df, psi, triggers, "short")
    assert float(rets.iloc[0]) > 0


def test_long_return_formula():
    """Verify: R_long = log(C / psi_u)."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [105.0],
        "low": [99.0],
        "close": [103.0],
    })
    psi = pd.Series([101.0])
    triggers = pd.Series([True])
    rets = compute_trade_returns(df, psi, triggers, "long")
    expected = np.log(103.0 / 101.0)
    assert abs(float(rets.iloc[0]) - expected) < 1e-12


def test_short_return_formula():
    """Verify: R_short_adj = log(psi_l / C)."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [101.0],
        "low": [95.0],
        "close": [97.0],
    })
    psi = pd.Series([98.0])
    triggers = pd.Series([True])
    rets = compute_trade_returns(df, psi, triggers, "short")
    expected = np.log(98.0 / 97.0)
    assert abs(float(rets.iloc[0]) - expected) < 1e-12


def test_no_triggers_returns_empty():
    """No triggers should return empty Series."""
    df = make_ohlc(20)
    psi = pd.Series(np.ones(20) * 1e9)  # impossibly high threshold
    triggers = detect_triggers(df, psi, "long")
    rets = compute_trade_returns(df, psi, triggers, "long")
    assert len(rets) == 0


# ---------------------------------------------------------------------------
# run_orb_analysis tests
# ---------------------------------------------------------------------------

def test_run_orb_analysis_returns_correct_structure():
    """run_orb_analysis should return dicts keyed by (alpha, side)."""
    df = make_ohlc(300)
    alphas = [0.10, 0.05]
    thresholds, results = run_orb_analysis(df, alphas)
    assert len(thresholds) == 4
    assert len(results) == 4
    for alpha in alphas:
        assert (alpha, "long") in results
        assert (alpha, "short") in results


def test_run_orb_analysis_trigger_counts_decrease_with_alpha():
    """Smaller alpha → fewer triggers (more extreme threshold)."""
    df = make_ohlc(1000)
    alphas = [0.10, 0.01]
    _, results = run_orb_analysis(df, alphas)
    assert results[(0.10, "long")].n_triggers >= results[(0.01, "long")].n_triggers
    assert results[(0.10, "short")].n_triggers >= results[(0.01, "short")].n_triggers


def test_run_orb_analysis_success_freq_in_range():
    """Success frequency should be in [0, 1]."""
    df = make_ohlc(500)
    _, results = run_orb_analysis(df, [0.10])
    for key, r in results.items():
        if r.n_triggers > 0:
            assert 0.0 <= r.success_freq <= 1.0


def test_run_orb_analysis_mean_return_in_percent():
    """Mean return should be in percent form (typically small, e.g. < 10%)."""
    df = make_ohlc(500)
    _, results = run_orb_analysis(df, [0.10])
    for key, r in results.items():
        if r.n_triggers > 0:
            # Sanity check: percent returns should be reasonable
            assert abs(r.mean_return) < 50.0


def test_run_orb_analysis_empty_df_raises():
    """Empty DataFrame should raise ValueError."""
    df = pd.DataFrame(columns=["open", "high", "low", "close"])
    with pytest.raises(ValueError):
        run_orb_analysis(df, [0.10])


def test_run_orb_analysis_both_sides_independent():
    """Long and short triggers are evaluated independently."""
    df = make_ohlc(500)
    _, results = run_orb_analysis(df, [0.10])
    # Both sides can have different trigger counts
    n_long = results[(0.10, "long")].n_triggers
    n_short = results[(0.10, "short")].n_triggers
    # Both should be positive for alpha=10%
    assert n_long > 0
    assert n_short > 0


# ---------------------------------------------------------------------------
# build_bootstrap_tuples tests
# ---------------------------------------------------------------------------

def test_bootstrap_tuples_shape():
    """Bootstrap tuples should have shape (n-1, 4)."""
    df = make_ohlc(100)
    tuples = build_bootstrap_tuples(df)
    assert tuples.shape == (99, 4)


def test_bootstrap_tuples_high_deviation_positive():
    """High deviation from open (R_h = log(H/O)) should be >= 0."""
    df = make_ohlc(200)
    tuples = build_bootstrap_tuples(df)
    r_h = tuples[:, 1]
    assert (r_h >= 0).all()


def test_bootstrap_tuples_low_deviation_negative():
    """Low deviation from open (R_l = log(L/O)) should be <= 0."""
    df = make_ohlc(200)
    tuples = build_bootstrap_tuples(df)
    r_l = tuples[:, 2]
    assert (r_l <= 0).all()


def test_bootstrap_tuples_single_row_raises():
    """Single-row DataFrame should produce empty tuples (n-1=0)."""
    df = make_ohlc(1)
    tuples = build_bootstrap_tuples(df)
    assert tuples.shape[0] == 0
