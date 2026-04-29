"""
Utility functions for OHLC validation and descriptive statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate OHLC consistency and return only valid rows.

    Conditions per trading day:
      H_t >= max(O_t, C_t)
      L_t <= min(O_t, C_t)
      L_t <= H_t
      All prices strictly positive

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns ['open', 'high', 'low', 'close'].

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only OHLC-consistent rows.
    """
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")

    mask = (
        (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
        & (df["low"] <= df["high"])
        & (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
    )
    n_invalid = (~mask).sum()
    if n_invalid > 0:
        print(f"[validate_ohlc] Dropped {n_invalid} invalid OHLC rows.")
    return df[mask].copy()


def compute_descriptive_stats(returns: pd.Series) -> dict:
    """
    Compute Table 1 descriptive statistics for open-to-close log returns.

    Returns values in percent-style (multiplied by 100) to match paper reporting.

    Parameters
    ----------
    returns : pd.Series
        Open-to-close log returns in decimal form: log(C/O).

    Returns
    -------
    dict
        Keys: obs, mean, std, min, max, skewness, kurtosis, jarque_bera, jb_pvalue.
        All return statistics are in percent form (×100).
    """
    r_pct = returns * 100.0  # convert to percent for reporting

    n = len(r_pct)
    mean_val = float(r_pct.mean())
    std_val = float(r_pct.std(ddof=1))
    min_val = float(r_pct.min())
    max_val = float(r_pct.max())
    skew_val = float(stats.skew(r_pct, bias=False))
    # Excess kurtosis (Fisher definition, bias-corrected)
    kurt_val = float(stats.kurtosis(r_pct, fisher=True, bias=False))
    jb_stat, jb_pval = stats.jarque_bera(r_pct)

    return {
        "obs": n,
        "mean": mean_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "jarque_bera": float(jb_stat),
        "jb_pvalue": float(jb_pval),
    }


def slice_sample(
    df: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """
    Slice a DataFrame to a date range (inclusive on both ends).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a DatetimeIndex.
    start : str
        Start date string, e.g. '1983-03-30'.
    end : str
        End date string, e.g. '2011-01-26'.

    Returns
    -------
    pd.DataFrame
        Sliced DataFrame.
    """
    return df.loc[start:end].copy()


def sample_windows() -> list[dict]:
    """
    Return the four analysis windows defined in the paper.

    Returns
    -------
    list of dict
        Each dict has keys 'label', 'start', 'end'.
    """
    return [
        {"label": "Full Sample",  "start": "1983-03-30", "end": "2011-01-26"},
        {"label": "Sub1 (1983-1992)", "start": "1983-03-30", "end": "1992-06-29"},
        {"label": "Sub2 (1992-2001)", "start": "1992-06-30", "end": "2001-10-11"},
        {"label": "Sub3 (2001-2011)", "start": "2001-10-12", "end": "2011-01-26"},
    ]


def alpha_grid() -> list[float]:
    """
    Return the tail-probability alpha grid used in the paper.

    Returns
    -------
    list of float
        [0.10, 0.05, 0.01, 0.005, 0.001]
    """
    return [0.10, 0.05, 0.01, 0.005, 0.001]
