"""
Core Opening Range Breakout (ORB) logic for daily OHLC data.

Implements the paper's ex post ORB methodology:
  - Threshold estimation from sample moments
  - Trigger detection (long/short)
  - Trade return computation
  - Aggregation of ORB statistics

Custom implementation — Context7 found no library equivalent (paper methodology).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ORBThreshold:
    """
    Threshold parameters for a single (alpha, side) combination.

    Attributes
    ----------
    alpha : float
        Tail probability (e.g. 0.10 for 10%).
    side : str
        'long' or 'short'.
    rho : float
        Threshold return in decimal form (e.g. 0.009388 for 0.9388%).
    rho_pct : float
        Threshold return in percent form (rho * 100).
    """
    alpha: float
    side: str
    rho: float
    rho_pct: float


@dataclass
class ORBResult:
    """
    Aggregated ORB statistics for one (sample window, alpha, side).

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
    success_freq : float
        Fraction of triggered trades with positive sign-adjusted return.
    mean_return : float
        Mean sign-adjusted trade return in percent.
    mean_return_dec : float
        Mean sign-adjusted trade return in decimal.
    trade_returns : np.ndarray
        Array of individual sign-adjusted trade returns (decimal).
    bootstrap_pvalue : Optional[float]
        One-sided bootstrap p-value (H0: mean return = 0, H1: > 0).
    """
    alpha: float
    side: str
    rho_pct: float
    n_triggers: int
    success_freq: float
    mean_return: float        # percent
    mean_return_dec: float    # decimal
    trade_returns: np.ndarray = field(default_factory=lambda: np.array([]))
    bootstrap_pvalue: Optional[float] = None


# ---------------------------------------------------------------------------
# Threshold estimation
# ---------------------------------------------------------------------------

def estimate_thresholds(
    oc_returns: pd.Series,
    alphas: list[float],
) -> dict[tuple[float, str], ORBThreshold]:
    """
    Estimate long and short ORB threshold returns for each alpha.

    Uses sample mean and std of open-to-close log returns within the
    analysis window (ex post, full-window estimation as per the paper).

    Long threshold:  rho_L = mu_hat + sigma_hat * z(1 - alpha)
    Short threshold: rho_S = mu_hat + sigma_hat * z(alpha)

    Parameters
    ----------
    oc_returns : pd.Series
        Open-to-close log returns log(C/O) in decimal form.
    alphas : list of float
        Tail probabilities, e.g. [0.10, 0.05, 0.01, 0.005, 0.001].

    Returns
    -------
    dict
        Keys are (alpha, side) tuples; values are ORBThreshold objects.
    """
    mu_hat = float(oc_returns.mean())
    sigma_hat = float(oc_returns.std(ddof=1))

    thresholds: dict[tuple[float, str], ORBThreshold] = {}
    for alpha in alphas:
        # Long: upper tail threshold
        z_long = stats.norm.ppf(1.0 - alpha)
        rho_long = mu_hat + sigma_hat * z_long

        # Short: lower tail threshold (will be negative)
        z_short = stats.norm.ppf(alpha)
        rho_short = mu_hat + sigma_hat * z_short

        thresholds[(alpha, "long")] = ORBThreshold(
            alpha=alpha,
            side="long",
            rho=rho_long,
            rho_pct=rho_long * 100.0,
        )
        thresholds[(alpha, "short")] = ORBThreshold(
            alpha=alpha,
            side="short",
            rho=rho_short,
            rho_pct=rho_short * 100.0,
        )

    return thresholds


# ---------------------------------------------------------------------------
# Trigger detection and trade return computation
# ---------------------------------------------------------------------------

def compute_trigger_prices(
    df: pd.DataFrame,
    threshold: ORBThreshold,
) -> pd.Series:
    """
    Compute daily threshold prices from the day's open and threshold return.

    Uses simple-return threshold form as per the paper:
      psi_u = (1 + rho_L) * O_t   (long upper threshold)
      psi_l = (1 + rho_S) * O_t   (short lower threshold)

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame with 'open' column.
    threshold : ORBThreshold
        Threshold parameters for one (alpha, side).

    Returns
    -------
    pd.Series
        Daily threshold prices indexed like df.
    """
    return (1.0 + threshold.rho) * df["open"]


def detect_triggers(
    df: pd.DataFrame,
    threshold_prices: pd.Series,
    side: str,
) -> pd.Series:
    """
    Detect trigger days using strict inequalities.

    Long trigger:  H_t > psi_u
    Short trigger: L_t < psi_l

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame.
    threshold_prices : pd.Series
        Daily threshold prices.
    side : str
        'long' or 'short'.

    Returns
    -------
    pd.Series
        Boolean Series; True on trigger days.
    """
    if side == "long":
        result = df["high"].values > threshold_prices.values
        return pd.Series(result, index=df.index)
    elif side == "short":
        result = df["low"].values < threshold_prices.values
        return pd.Series(result, index=df.index)
    else:
        raise ValueError(f"side must be 'long' or 'short', got '{side}'")


def compute_trade_returns(
    df: pd.DataFrame,
    threshold_prices: pd.Series,
    triggers: pd.Series,
    side: str,
) -> pd.Series:
    """
    Compute sign-adjusted inferred same-day trade returns for triggered days.

    Long:  R_t^long       = log(C_t / psi_u_t)
    Short: R_t^short_adj  = log(psi_l_t / C_t)  [sign-adjusted for profitability]

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame.
    threshold_prices : pd.Series
        Daily threshold prices.
    triggers : pd.Series
        Boolean trigger mask.
    side : str
        'long' or 'short'.

    Returns
    -------
    pd.Series
        Trade returns (decimal) for triggered days only.
    """
    trigger_mask = triggers.values  # boolean numpy array
    triggered_close = df["close"].values[trigger_mask]
    triggered_psi = threshold_prices.values[trigger_mask]

    if side == "long":
        ret_values = np.log(triggered_close / triggered_psi)
    elif side == "short":
        ret_values = np.log(triggered_psi / triggered_close)
    else:
        raise ValueError(f"side must be 'long' or 'short', got '{side}'")

    triggered_index = df.index[trigger_mask]
    return pd.Series(ret_values, index=triggered_index)


# ---------------------------------------------------------------------------
# Main ORB analysis function
# ---------------------------------------------------------------------------

def run_orb_analysis(
    df: pd.DataFrame,
    alphas: list[float],
) -> tuple[dict[tuple[float, str], ORBThreshold], dict[tuple[float, str], ORBResult]]:
    """
    Run the full ORB analysis for a given OHLC sample window.

    Computes thresholds, detects triggers, computes trade returns, and
    aggregates statistics for all (alpha, side) combinations.

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame for the analysis window.
    alphas : list of float
        Tail probabilities.

    Returns
    -------
    tuple
        (thresholds_dict, results_dict)
        Both keyed by (alpha, side) tuples.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # Open-to-close log returns (decimal)
    oc_returns = np.log(df["close"] / df["open"])

    # Estimate thresholds from sample moments (ex post, full-window)
    thresholds = estimate_thresholds(oc_returns, alphas)

    results: dict[tuple[float, str], ORBResult] = {}

    for (alpha, side), threshold in thresholds.items():
        # Compute threshold prices for each day
        psi = compute_trigger_prices(df, threshold)

        # Detect trigger days
        triggers = detect_triggers(df, psi, side)

        # Compute trade returns for triggered days
        trade_returns = compute_trade_returns(df, psi, triggers, side)

        n_triggers = int(triggers.sum())

        if n_triggers == 0:
            results[(alpha, side)] = ORBResult(
                alpha=alpha,
                side=side,
                rho_pct=threshold.rho_pct,
                n_triggers=0,
                success_freq=np.nan,
                mean_return=np.nan,
                mean_return_dec=np.nan,
                trade_returns=np.array([]),
            )
            continue

        trade_returns_arr = trade_returns.values
        mean_ret_dec = float(np.mean(trade_returns_arr))
        success_freq = float(np.mean(trade_returns_arr > 0))

        results[(alpha, side)] = ORBResult(
            alpha=alpha,
            side=side,
            rho_pct=threshold.rho_pct,
            n_triggers=n_triggers,
            success_freq=success_freq,
            mean_return=mean_ret_dec * 100.0,  # percent
            mean_return_dec=mean_ret_dec,
            trade_returns=trade_returns_arr,
        )

    return thresholds, results


# ---------------------------------------------------------------------------
# Bootstrap tuples construction
# ---------------------------------------------------------------------------

def build_bootstrap_tuples(df: pd.DataFrame) -> np.ndarray:
    """
    Build the OHLC-consistent bootstrap tuples as defined in the paper.

    Tuple components (all log-return form):
      R_t^o = log(O_t / O_{t-1})   open-to-open return
      R_t^h = log(H_t / O_t)       high deviation from open
      R_t^l = log(L_t / O_t)       low deviation from open
      R_t^c = log(C_t / O_t)       close deviation from open

    Uses observations t = 2, ..., T (requires previous open for R_t^o).

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame.

    Returns
    -------
    np.ndarray
        Shape (T-1, 4) array of tuples [R_o, R_h, R_l, R_c].
    """
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # t = 1, ..., T-1 (0-indexed: 1 to T-1)
    r_o = np.log(opens[1:] / opens[:-1])       # open-to-open
    r_h = np.log(highs[1:] / opens[1:])        # high deviation from open
    r_l = np.log(lows[1:] / opens[1:])         # low deviation from open
    r_c = np.log(closes[1:] / opens[1:])       # close deviation from open

    return np.column_stack([r_o, r_h, r_l, r_c])
