"""
Visualization module: tables and figures for ORB replication.

Produces:
  - Table 1: Descriptive statistics of log(C/O) returns
  - Table 2: ORB statistics by sample window, side, and alpha
  - Figure 2 analogue: Daily opening price series
  - Figure 3 analogue: Average ORB returns vs. alpha
  - Extension tables for transaction cost sensitivity (exp_2)
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.orb_core import ORBResult
from src.transaction_costs import CostAdjustedResult


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

sns.set_theme(style="whitegrid", palette="muted")
FIGURE_DPI = 150
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Table 1: Descriptive statistics
# ---------------------------------------------------------------------------

def format_table1(stats_dict: dict, window_label: str = "Full Sample") -> pd.DataFrame:
    """
    Format Table 1 descriptive statistics as a DataFrame.

    Parameters
    ----------
    stats_dict : dict
        Output of utils.compute_descriptive_stats().
    window_label : str
        Label for the sample window.

    Returns
    -------
    pd.DataFrame
        Formatted Table 1.
    """
    rows = {
        "Sample": window_label,
        "Obs": stats_dict["obs"],
        "Mean (%)": f"{stats_dict['mean']:.4f}",
        "Std Dev (%)": f"{stats_dict['std']:.4f}",
        "Min (%)": f"{stats_dict['min']:.4f}",
        "Max (%)": f"{stats_dict['max']:.4f}",
        "Skewness": f"{stats_dict['skewness']:.4f}",
        "Kurtosis": f"{stats_dict['kurtosis']:.4f}",
        "Jarque-Bera": f"{stats_dict['jarque_bera']:.0f}",
        "JB p-value": f"{stats_dict['jb_pvalue']:.4f}",
    }
    return pd.DataFrame([rows])


def print_table1(stats_dict: dict, window_label: str = "Full Sample") -> None:
    """Print Table 1 to stdout."""
    df = format_table1(stats_dict, window_label)
    print(f"\n{'='*70}")
    print(f"TABLE 1: Descriptive Statistics — {window_label}")
    print(f"{'='*70}")
    print(df.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Table 2: ORB statistics
# ---------------------------------------------------------------------------

def format_table2(
    results: dict[tuple[float, str], ORBResult],
    window_label: str,
) -> pd.DataFrame:
    """
    Format Table 2 ORB statistics as a DataFrame.

    Parameters
    ----------
    results : dict
        ORBResult objects keyed by (alpha, side).
    window_label : str
        Label for the sample window.

    Returns
    -------
    pd.DataFrame
        Formatted Table 2 with columns:
        Side, Alpha(%), Rho(%), N, Freq., Avg Return(%), p-value.
    """
    rows = []
    for side in ["long", "short"]:
        for alpha in sorted({k[0] for k in results.keys()}, reverse=True):
            key = (alpha, side)
            if key not in results:
                continue
            r = results[key]
            rows.append({
                "Sample": window_label,
                "Side": side.capitalize(),
                "Alpha (%)": f"{alpha*100:.1f}",
                "Rho (%)": f"{r.rho_pct:.4f}" if not np.isnan(r.rho_pct) else "N/A",
                "N": r.n_triggers,
                "Freq.": f"{r.success_freq:.4f}" if not np.isnan(r.success_freq) else "N/A",
                "Avg Return (%)": f"{r.mean_return:.4f}" if not np.isnan(r.mean_return) else "N/A",
                "p-value": (
                    f"{r.bootstrap_pvalue:.4f}"
                    if r.bootstrap_pvalue is not None and not np.isnan(r.bootstrap_pvalue)
                    else "N/A"
                ),
            })
    return pd.DataFrame(rows)


def print_table2(
    results: dict[tuple[float, str], ORBResult],
    window_label: str,
) -> None:
    """Print Table 2 to stdout."""
    df = format_table2(results, window_label)
    print(f"\n{'='*90}")
    print(f"TABLE 2: ORB Statistics — {window_label}")
    print(f"{'='*90}")
    print(df.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Figure 2 analogue: Daily opening price series
# ---------------------------------------------------------------------------

def plot_opening_prices(
    df: pd.DataFrame,
    window_label: str = "Full Sample",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot the daily opening price series (Figure 2 analogue).

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame with DatetimeIndex.
    window_label : str
        Label for the plot title.
    save_path : str, optional
        File path to save the figure. If None, saves to results/.
    """
    _ensure_results_dir()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df["open"], color="steelblue", linewidth=0.8, label="Open Price")
    ax.set_title(f"Figure 2: Daily Opening Price — {window_label}", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(10))
    plt.xticks(rotation=30)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "figure2_opening_prices.png")
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"[visualization] Saved Figure 2 to {save_path}")


# ---------------------------------------------------------------------------
# Figure 3 analogue: Average ORB returns vs. alpha
# ---------------------------------------------------------------------------

def plot_orb_returns_vs_alpha(
    all_results: dict[str, dict[tuple[float, str], ORBResult]],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot average ORB returns as a function of alpha for all sample windows
    (Figure 3 analogue).

    Parameters
    ----------
    all_results : dict
        Keys are window labels; values are ORBResult dicts keyed by (alpha, side).
    save_path : str, optional
        File path to save the figure.
    """
    _ensure_results_dir()
    alphas_sorted = sorted({k[0] for results in all_results.values() for k in results.keys()})
    alpha_pct = [a * 100 for a in alphas_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    colors = plt.cm.tab10.colors  # type: ignore

    for ax, side in zip(axes, ["long", "short"]):
        for i, (label, results) in enumerate(all_results.items()):
            means = []
            for alpha in alphas_sorted:
                key = (alpha, side)
                r = results.get(key)
                if r and not np.isnan(r.mean_return):
                    means.append(r.mean_return)
                else:
                    means.append(np.nan)
            ax.plot(
                alpha_pct,
                means,
                marker="o",
                label=label,
                color=colors[i % len(colors)],
                linewidth=1.5,
            )

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"Figure 3: Avg {side.capitalize()} ORB Return vs. Alpha")
        ax.set_xlabel("Alpha (%)")
        ax.set_ylabel("Average Return (%)")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "figure3_orb_returns_vs_alpha.png")
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"[visualization] Saved Figure 3 to {save_path}")


# ---------------------------------------------------------------------------
# Extension: Transaction cost sensitivity table
# ---------------------------------------------------------------------------

def format_cost_table(
    cost_results: dict[tuple[float, str], CostAdjustedResult],
    window_label: str,
) -> pd.DataFrame:
    """
    Format transaction cost sensitivity table as a DataFrame.

    Parameters
    ----------
    cost_results : dict
        CostAdjustedResult objects keyed by (alpha, side).
    window_label : str
        Label for the sample window.

    Returns
    -------
    pd.DataFrame
        Formatted cost sensitivity table.
    """
    rows = []
    for side in ["long", "short"]:
        for alpha in sorted({k[0] for k in cost_results.keys()}, reverse=True):
            key = (alpha, side)
            if key not in cost_results:
                continue
            r = cost_results[key]
            rows.append({
                "Sample": window_label,
                "Side": side.capitalize(),
                "Alpha (%)": f"{alpha*100:.1f}",
                "N": r.n_triggers,
                "Gross Return (%)": f"{r.gross_mean_return:.4f}" if not np.isnan(r.gross_mean_return) else "N/A",
                "Net (0.08% RT) (%)": f"{r.net_mean_return_roundtrip:.4f}" if not np.isnan(r.net_mean_return_roundtrip) else "N/A",
                "Cost Reduction (bps)": f"{r.cost_reduction_bps:.2f}" if not np.isnan(r.cost_reduction_bps) else "N/A",
                "p-value (Gross)": (
                    f"{r.bootstrap_pvalue_gross:.4f}"
                    if r.bootstrap_pvalue_gross is not None and not np.isnan(r.bootstrap_pvalue_gross)
                    else "N/A"
                ),
                "p-value (Net RT)": (
                    f"{r.bootstrap_pvalue_net_roundtrip:.4f}"
                    if r.bootstrap_pvalue_net_roundtrip is not None and not np.isnan(r.bootstrap_pvalue_net_roundtrip)
                    else "N/A"
                ),
            })
    return pd.DataFrame(rows)


def print_cost_table(
    cost_results: dict[tuple[float, str], CostAdjustedResult],
    window_label: str,
) -> None:
    """Print transaction cost sensitivity table to stdout."""
    df = format_cost_table(cost_results, window_label)
    print(f"\n{'='*110}")
    print(f"EXP2 COST TABLE: Transaction Cost Sensitivity — {window_label}")
    print(f"{'='*110}")
    print(df.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Figure: Cost sensitivity — net vs gross returns
# ---------------------------------------------------------------------------

def plot_cost_sensitivity(
    all_cost_results: dict[str, dict[tuple[float, str], CostAdjustedResult]],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot gross vs. net (round-trip) average ORB returns across alpha values.

    Parameters
    ----------
    all_cost_results : dict
        Keys are window labels; values are CostAdjustedResult dicts.
    save_path : str, optional
        File path to save the figure.
    """
    _ensure_results_dir()
    alphas_sorted = sorted(
        {k[0] for results in all_cost_results.values() for k in results.keys()}
    )
    alpha_pct = [a * 100 for a in alphas_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    colors = plt.cm.tab10.colors  # type: ignore

    for ax, side in zip(axes, ["long", "short"]):
        for i, (label, cost_results) in enumerate(all_cost_results.items()):
            gross_means = []
            net_means = []
            for alpha in alphas_sorted:
                key = (alpha, side)
                r = cost_results.get(key)
                if r and not np.isnan(r.gross_mean_return):
                    gross_means.append(r.gross_mean_return)
                    net_means.append(r.net_mean_return_roundtrip)
                else:
                    gross_means.append(np.nan)
                    net_means.append(np.nan)

            c = colors[i % len(colors)]
            ax.plot(alpha_pct, gross_means, marker="o", color=c,
                    linewidth=1.5, label=f"{label} (gross)")
            ax.plot(alpha_pct, net_means, marker="s", color=c,
                    linewidth=1.5, linestyle="--", label=f"{label} (net RT)")

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"Cost Sensitivity: {side.capitalize()} ORB Returns")
        ax.set_xlabel("Alpha (%)")
        ax.set_ylabel("Average Return (%)")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.4)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "figure_cost_sensitivity.png")
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"[visualization] Saved cost sensitivity figure to {save_path}")


# ---------------------------------------------------------------------------
# Save all tables to CSV
# ---------------------------------------------------------------------------

def save_tables_to_csv(
    table1_rows: list[dict],
    table2_rows: list[dict],
    cost_rows: list[dict],
) -> None:
    """
    Save all formatted tables to CSV files in the results directory.

    Parameters
    ----------
    table1_rows : list of dict
        Rows for Table 1 (descriptive stats).
    table2_rows : list of dict
        Rows for Table 2 (ORB statistics).
    cost_rows : list of dict
        Rows for cost sensitivity table.
    """
    _ensure_results_dir()

    if table1_rows:
        pd.DataFrame(table1_rows).to_csv(
            os.path.join(RESULTS_DIR, "table1_descriptive_stats.csv"), index=False
        )
    if table2_rows:
        pd.DataFrame(table2_rows).to_csv(
            os.path.join(RESULTS_DIR, "table2_orb_statistics.csv"), index=False
        )
    if cost_rows:
        pd.DataFrame(cost_rows).to_csv(
            os.path.join(RESULTS_DIR, "table_cost_sensitivity.csv"), index=False
        )
    print(f"[visualization] Saved CSV tables to {RESULTS_DIR}/")
