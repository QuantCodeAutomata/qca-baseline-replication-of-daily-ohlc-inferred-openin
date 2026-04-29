"""
Tests for src/data_loader.py — OHLC data loading and synthetic generation.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import generate_synthetic_ohlc, load_ohlc
from src.utils import validate_ohlc, compute_descriptive_stats


# ---------------------------------------------------------------------------
# generate_synthetic_ohlc tests
# ---------------------------------------------------------------------------

def test_synthetic_ohlc_shape():
    """Synthetic data should have correct number of rows and 4 columns."""
    df = generate_synthetic_ohlc(n_obs=100, seed=0)
    assert len(df) == 100
    assert set(df.columns) == {"open", "high", "low", "close"}


def test_synthetic_ohlc_valid():
    """Synthetic data should pass OHLC validation."""
    df = generate_synthetic_ohlc(n_obs=500, seed=1)
    validated = validate_ohlc(df)
    assert len(validated) == len(df)


def test_synthetic_ohlc_positive_prices():
    """All synthetic prices should be strictly positive."""
    df = generate_synthetic_ohlc(n_obs=200, seed=2)
    assert (df > 0).all().all()


def test_synthetic_ohlc_high_ge_open_close():
    """High should be >= max(open, close)."""
    df = generate_synthetic_ohlc(n_obs=300, seed=3)
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()


def test_synthetic_ohlc_low_le_open_close():
    """Low should be <= min(open, close)."""
    df = generate_synthetic_ohlc(n_obs=300, seed=4)
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()


def test_synthetic_ohlc_datetime_index():
    """Synthetic data should have a DatetimeIndex."""
    df = generate_synthetic_ohlc(n_obs=50, seed=5)
    assert isinstance(df.index, pd.DatetimeIndex)


def test_synthetic_ohlc_reproducible():
    """Same seed should produce identical data."""
    df1 = generate_synthetic_ohlc(n_obs=100, seed=42)
    df2 = generate_synthetic_ohlc(n_obs=100, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_synthetic_ohlc_different_seeds_differ():
    """Different seeds should produce different data."""
    df1 = generate_synthetic_ohlc(n_obs=100, seed=0)
    df2 = generate_synthetic_ohlc(n_obs=100, seed=1)
    assert not df1["close"].equals(df2["close"])


def test_synthetic_ohlc_stats_reasonable():
    """Synthetic log(C/O) returns should have reasonable statistics."""
    df = generate_synthetic_ohlc(n_obs=6976, seed=42)
    oc_returns = np.log(df["close"] / df["open"])
    stats = compute_descriptive_stats(oc_returns)
    # Mean should be near 0 (within ±1%)
    assert abs(stats["mean"]) < 1.0
    # Std should be positive and reasonable (0.1% to 5%)
    assert 0.1 < stats["std"] < 5.0


def test_synthetic_ohlc_full_sample_size():
    """Full-sample synthetic data should have 6976 observations."""
    df = generate_synthetic_ohlc(n_obs=6976, seed=42)
    assert len(df) == 6976


# ---------------------------------------------------------------------------
# load_ohlc tests (using synthetic fallback)
# ---------------------------------------------------------------------------

def test_load_ohlc_returns_dataframe():
    """load_ohlc should return a non-empty DataFrame."""
    df = load_ohlc(
        ticker="CL",
        start="1983-03-30",
        end="2011-01-26",
        api_key="invalid_key_forces_fallback",
        use_synthetic_fallback=True,
        synthetic_seed=42,
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_load_ohlc_has_required_columns():
    """Loaded data should have open, high, low, close columns."""
    df = load_ohlc(
        use_synthetic_fallback=True,
        synthetic_seed=42,
    )
    assert set(df.columns) == {"open", "high", "low", "close"}


def test_load_ohlc_valid_ohlc():
    """Loaded data should pass OHLC validation."""
    df = load_ohlc(use_synthetic_fallback=True, synthetic_seed=42)
    validated = validate_ohlc(df)
    assert len(validated) == len(df)


def test_load_ohlc_no_fallback_raises():
    """Without fallback and invalid API key, should raise RuntimeError."""
    with pytest.raises(RuntimeError):
        load_ohlc(
            api_key="invalid_key",
            use_synthetic_fallback=False,
        )


def test_load_ohlc_date_range_respected():
    """Loaded data should be within the requested date range."""
    df = load_ohlc(
        start="1983-03-30",
        end="2011-01-26",
        use_synthetic_fallback=True,
        synthetic_seed=42,
    )
    assert df.index.min() >= pd.Timestamp("1983-03-30")
    assert df.index.max() <= pd.Timestamp("2011-01-26")
