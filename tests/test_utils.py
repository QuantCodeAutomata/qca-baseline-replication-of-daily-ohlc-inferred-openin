"""
Tests for src/utils.py — OHLC validation and descriptive statistics.
"""

import numpy as np
import pandas as pd
import pytest

from src.utils import (
    validate_ohlc,
    compute_descriptive_stats,
    slice_sample,
    sample_windows,
    alpha_grid,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_valid_ohlc(n: int = 100, seed: int = 0) -> pd.DataFrame:
    """Create a valid OHLC DataFrame for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n)
    opens = 50.0 + np.cumsum(rng.normal(0, 0.5, n))
    opens = np.maximum(opens, 1.0)
    closes = opens * np.exp(rng.normal(0, 0.01, n))
    highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, 0.005, n)))
    lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=dates,
    )


# ---------------------------------------------------------------------------
# validate_ohlc tests
# ---------------------------------------------------------------------------

def test_validate_ohlc_all_valid():
    """All valid rows should pass through unchanged."""
    df = make_valid_ohlc(50)
    result = validate_ohlc(df)
    assert len(result) == len(df)


def test_validate_ohlc_removes_high_below_open():
    """Rows where high < open should be removed."""
    df = make_valid_ohlc(10)
    df.iloc[3, df.columns.get_loc("high")] = df.iloc[3]["open"] * 0.5  # high < open
    result = validate_ohlc(df)
    assert len(result) == 9


def test_validate_ohlc_removes_low_above_close():
    """Rows where low > close should be removed."""
    df = make_valid_ohlc(10)
    df.iloc[5, df.columns.get_loc("low")] = df.iloc[5]["close"] * 2.0  # low > close
    result = validate_ohlc(df)
    assert len(result) == 9


def test_validate_ohlc_removes_negative_prices():
    """Rows with non-positive prices should be removed."""
    df = make_valid_ohlc(10)
    df.iloc[2, df.columns.get_loc("open")] = -1.0
    result = validate_ohlc(df)
    assert len(result) == 9


def test_validate_ohlc_missing_columns():
    """Missing OHLC columns should raise ValueError."""
    df = pd.DataFrame({"open": [1.0], "high": [2.0]})
    with pytest.raises(ValueError, match="Missing OHLC columns"):
        validate_ohlc(df)


def test_validate_ohlc_empty_dataframe():
    """Empty DataFrame should return empty DataFrame."""
    df = pd.DataFrame(columns=["open", "high", "low", "close"])
    result = validate_ohlc(df)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# compute_descriptive_stats tests
# ---------------------------------------------------------------------------

def test_descriptive_stats_keys():
    """Output should contain all required keys."""
    returns = pd.Series(np.random.normal(0, 0.01, 1000))
    stats = compute_descriptive_stats(returns)
    required_keys = {"obs", "mean", "std", "min", "max", "skewness", "kurtosis",
                     "jarque_bera", "jb_pvalue"}
    assert required_keys.issubset(set(stats.keys()))


def test_descriptive_stats_obs_count():
    """Obs count should match input length."""
    n = 500
    returns = pd.Series(np.random.normal(0, 0.01, n))
    stats = compute_descriptive_stats(returns)
    assert stats["obs"] == n


def test_descriptive_stats_percent_form():
    """Stats should be in percent form (mean of 0.01 decimal → ~1.0 percent)."""
    returns = pd.Series(np.full(100, 0.01))  # constant 1% return
    stats = compute_descriptive_stats(returns)
    assert abs(stats["mean"] - 1.0) < 1e-6


def test_descriptive_stats_std_positive():
    """Standard deviation should be non-negative."""
    returns = pd.Series(np.random.normal(0, 0.005, 200))
    stats = compute_descriptive_stats(returns)
    assert stats["std"] >= 0


def test_descriptive_stats_min_max_ordering():
    """Min should be <= mean <= max."""
    returns = pd.Series(np.random.normal(0, 0.01, 300))
    stats = compute_descriptive_stats(returns)
    assert stats["min"] <= stats["mean"] <= stats["max"]


def test_descriptive_stats_jb_pvalue_range():
    """JB p-value should be in [0, 1]."""
    returns = pd.Series(np.random.normal(0, 0.01, 500))
    stats = compute_descriptive_stats(returns)
    assert 0.0 <= stats["jb_pvalue"] <= 1.0


def test_descriptive_stats_single_value():
    """Single-value series should not crash (std=0, skew=0)."""
    returns = pd.Series([0.005])
    stats = compute_descriptive_stats(returns)
    assert stats["obs"] == 1


# ---------------------------------------------------------------------------
# slice_sample tests
# ---------------------------------------------------------------------------

def test_slice_sample_basic():
    """Slice should return rows within the date range."""
    df = make_valid_ohlc(500)
    sliced = slice_sample(df, "2000-06-01", "2001-01-01")
    assert sliced.index.min() >= pd.Timestamp("2000-06-01")
    assert sliced.index.max() <= pd.Timestamp("2001-01-01")


def test_slice_sample_empty_range():
    """Slice outside data range should return empty DataFrame."""
    df = make_valid_ohlc(50)
    sliced = slice_sample(df, "1990-01-01", "1990-12-31")
    assert len(sliced) == 0


# ---------------------------------------------------------------------------
# sample_windows and alpha_grid tests
# ---------------------------------------------------------------------------

def test_sample_windows_count():
    """Should return exactly 4 windows."""
    windows = sample_windows()
    assert len(windows) == 4


def test_sample_windows_keys():
    """Each window should have label, start, end."""
    for w in sample_windows():
        assert "label" in w
        assert "start" in w
        assert "end" in w


def test_alpha_grid_values():
    """Alpha grid should contain exactly the paper's 5 values."""
    alphas = alpha_grid()
    expected = {0.10, 0.05, 0.01, 0.005, 0.001}
    assert set(alphas) == expected


def test_alpha_grid_range():
    """All alpha values should be in (0, 1)."""
    for a in alpha_grid():
        assert 0 < a < 1
