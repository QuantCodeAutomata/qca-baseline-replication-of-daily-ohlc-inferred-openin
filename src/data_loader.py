"""
Data loading module for U.S. crude oil futures continuous daily OHLC series.

Primary source: massive API (Polygon.io-compatible).
Fallback: synthetic OHLC data matching the paper's statistical properties,
used when live data is unavailable or for testing.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from src.utils import validate_ohlc


# ---------------------------------------------------------------------------
# Massive API loader
# ---------------------------------------------------------------------------

def load_from_massive(
    ticker: str = "CL",
    start: str = "1983-03-30",
    end: str = "2011-01-26",
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLC data from the massive API for a given ticker.

    Parameters
    ----------
    ticker : str
        Futures ticker symbol (e.g. 'CL' for crude oil).
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    api_key : str, optional
        API key; defaults to MASSIVE_TOKEN environment variable.

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and columns ['open', 'high', 'low', 'close'].
        Returns empty DataFrame if fetch fails.
    """
    key = api_key or os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
    if not key:
        warnings.warn("MASSIVE_TOKEN not set; cannot fetch live data.")
        return pd.DataFrame()

    try:
        from massive import RESTClient  # type: ignore

        client = RESTClient(api_key=key)
        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=start,
            to=end,
            limit=50000,
        ):
            aggs.append(a)

        if not aggs:
            warnings.warn(f"No data returned for ticker={ticker}.")
            return pd.DataFrame()

        records = []
        for a in aggs:
            records.append(
                {
                    "date": pd.Timestamp(a.timestamp, unit="ms"),
                    "open": float(a.open),
                    "high": float(a.high),
                    "low": float(a.low),
                    "close": float(a.close),
                }
            )

        df = pd.DataFrame(records).set_index("date").sort_index()
        df.index = pd.to_datetime(df.index).normalize()
        df = df[~df.index.duplicated(keep="first")]
        return df

    except Exception as exc:
        warnings.warn(f"massive API fetch failed: {exc}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Synthetic data generator (fallback / testing)
# ---------------------------------------------------------------------------

def generate_synthetic_ohlc(
    n_obs: int = 6976,
    start: str = "1983-03-30",
    seed: int = 42,
    target_mean_pct: float = 0.02,
    target_std_pct: float = 0.72,
    target_skew: float = 0.16,
    target_kurt: float = 10.26,
    initial_price: float = 30.0,
) -> pd.DataFrame:
    """
    Generate synthetic daily OHLC data calibrated to the paper's full-sample
    descriptive statistics for log(C/O) returns.

    The generator uses a Student-t distribution to approximate the fat tails
    (excess kurtosis ~10.26) and skewness observed in crude oil futures.

    Parameters
    ----------
    n_obs : int
        Number of trading days to generate.
    start : str
        Start date for the synthetic series.
    seed : int
        Random seed for reproducibility.
    target_mean_pct : float
        Target mean of log(C/O) in percent.
    target_std_pct : float
        Target std of log(C/O) in percent.
    target_skew : float
        Target skewness (used for reference; approximated via t-dist).
    target_kurt : float
        Target excess kurtosis (used to calibrate degrees of freedom).
    initial_price : float
        Starting open price.

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and columns ['open', 'high', 'low', 'close'].
    """
    rng = np.random.default_rng(seed)

    # Calibrate Student-t degrees of freedom from excess kurtosis:
    # excess_kurt = 6 / (df - 4) => df = 6 / excess_kurt + 4
    df_t = max(6.0 / target_kurt + 4.0, 4.5)

    # Generate open-to-close log returns (decimal)
    mean_dec = target_mean_pct / 100.0
    std_dec = target_std_pct / 100.0

    raw = rng.standard_t(df=df_t, size=n_obs)
    # Standardize and rescale
    raw = (raw - raw.mean()) / raw.std(ddof=1)
    oc_returns = mean_dec + std_dec * raw  # log(C/O)

    # Generate open-to-open log returns (slightly smaller vol)
    oo_returns = rng.normal(loc=mean_dec * 0.5, scale=std_dec * 0.8, size=n_obs)

    # Generate intraday high/low deviations from open (always positive for high,
    # always negative for low)
    intraday_vol = std_dec * 1.5
    high_dev = np.abs(rng.normal(loc=intraday_vol, scale=intraday_vol * 0.5, size=n_obs))
    low_dev = -np.abs(rng.normal(loc=intraday_vol, scale=intraday_vol * 0.5, size=n_obs))

    # Build price series
    dates = pd.bdate_range(start=start, periods=n_obs)

    opens = np.zeros(n_obs)
    opens[0] = initial_price
    for i in range(1, n_obs):
        opens[i] = opens[i - 1] * np.exp(oo_returns[i])

    closes = opens * np.exp(oc_returns)

    # High must be >= max(O, C); Low must be <= min(O, C)
    highs = np.maximum(opens, closes) * np.exp(np.abs(high_dev))
    lows = np.minimum(opens, closes) * np.exp(low_dev)  # low_dev is negative

    # Ensure all prices positive
    highs = np.maximum(highs, opens * 1.0001)
    lows = np.minimum(lows, opens * 0.9999)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=dates,
    )
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Main loader with fallback
# ---------------------------------------------------------------------------

def load_ohlc(
    ticker: str = "CL",
    start: str = "1983-03-30",
    end: str = "2011-01-26",
    api_key: Optional[str] = None,
    use_synthetic_fallback: bool = True,
    synthetic_seed: int = 42,
) -> pd.DataFrame:
    """
    Load daily OHLC data for crude oil futures.

    Attempts to fetch from the massive API first. Falls back to synthetic
    data if the API is unavailable or returns insufficient data.

    Parameters
    ----------
    ticker : str
        Futures ticker symbol.
    start : str
        Start date.
    end : str
        End date.
    api_key : str, optional
        massive API key; defaults to MASSIVE_TOKEN env var.
    use_synthetic_fallback : bool
        If True, generate synthetic data when live data is unavailable.
    synthetic_seed : int
        Random seed for synthetic data generation.

    Returns
    -------
    pd.DataFrame
        Validated OHLC DataFrame with DatetimeIndex.

    Raises
    ------
    RuntimeError
        If no data is available and fallback is disabled.
    """
    df = load_from_massive(ticker=ticker, start=start, end=end, api_key=api_key)

    # Estimate expected trading days in the requested range
    expected_days = len(pd.bdate_range(start=start, end=end))
    # Use synthetic if data is empty, too short, or doesn't cover the start date
    needs_fallback = (
        df.empty
        or len(df) < 100
        or (len(df) < expected_days * 0.5)
        or (not df.empty and df.index.min() > pd.Timestamp(start) + pd.Timedelta(days=365))
    )

    if needs_fallback:
        if not use_synthetic_fallback:
            raise RuntimeError(
                "No live data available and synthetic fallback is disabled."
            )
        print(
            "[load_ohlc] Live data insufficient for full sample. Using synthetic OHLC data "
            "calibrated to paper's full-sample statistics."
        )
        df = generate_synthetic_ohlc(n_obs=expected_days, start=start, seed=synthetic_seed)

    # Validate OHLC consistency
    df = validate_ohlc(df)

    # Restrict to requested date range
    df = df.loc[start:end]

    print(f"[load_ohlc] Loaded {len(df)} trading days from {df.index[0].date()} "
          f"to {df.index[-1].date()}.")
    return df
