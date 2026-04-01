"""
risk_metrics.py — VaR and Expected Shortfall computation.

Implements:
- Historical Simulation VaR
- Monte Carlo Simulation VaR
- Expected Shortfall (CVaR)
- Portfolio loss distribution analysis

Shocks are applied to rates and credit spreads. P&L is estimated
using the duration-convexity approximation:
    ΔP/P ≈ -D * Δy + 0.5 * C * (Δy)^2

This is a standard first/second-order approximation used in
bank risk management for linear rate products.
"""

import numpy as np
import pandas as pd


def historical_var(portfolio_df: pd.DataFrame,
                   historical_df: pd.DataFrame,
                   confidence_levels: list = [0.95, 0.99]) -> dict:
    """
    Historical simulation VaR.

    For each historical day's rate and spread changes, compute
    portfolio P&L using duration-convexity approximation.

    Returns VaR, ES, and full loss distribution.
    """
    rate_changes = historical_df["rate_change_bps"].values / 10000.0
    spread_changes = historical_df["spread_change_bps"].values / 10000.0

    n_scenarios = len(rate_changes)
    portfolio_pnl = np.zeros(n_scenarios)

    for _, bond in portfolio_df.iterrows():
        dur = bond["mod_duration"]
        conv = bond["convexity"]
        mv = bond["market_value"]
        is_govt = bond["bond_type"] == "government"

        for s in range(n_scenarios):
            # Government bonds: rate shock only
            # Corporate bonds: rate + spread shock
            dy = rate_changes[s]
            if not is_govt:
                dy += spread_changes[s]

            # Duration-convexity approximation
            pnl = mv * (-dur * dy + 0.5 * conv * dy**2)
            portfolio_pnl[s] += pnl

    # Sort losses (negative P&L = loss)
    results = {}
    results["pnl_distribution"] = portfolio_pnl
    results["mean_pnl"] = np.mean(portfolio_pnl)
    results["std_pnl"] = np.std(portfolio_pnl)

    for cl in confidence_levels:
        # VaR is the loss at the (1-cl) percentile of P&L
        var_value = -np.percentile(portfolio_pnl, (1 - cl) * 100)
        # ES is the average loss beyond VaR
        losses = -portfolio_pnl
        es_value = np.mean(losses[losses >= var_value])
        results[f"var_{int(cl*100)}"] = var_value
        results[f"es_{int(cl*100)}"] = es_value

    return results


def monte_carlo_var(portfolio_df: pd.DataFrame,
                    n_simulations: int = 10000,
                    rate_vol_bps: float = 3.0,
                    spread_vol_bps: float = 2.0,
                    correlation: float = 0.4,
                    confidence_levels: list = [0.95, 0.99],
                    seed: int = 42) -> dict:
    """
    Monte Carlo simulation VaR.

    Simulates correlated rate and spread shocks from a bivariate
    normal distribution, then computes portfolio P&L.

    Parameters:
        rate_vol_bps: Daily rate volatility in basis points
        spread_vol_bps: Daily spread volatility in basis points
        correlation: Correlation between rate and spread shocks
    """
    np.random.seed(seed)

    # Covariance matrix for [rate_shock, spread_shock]
    rate_vol = rate_vol_bps / 10000.0
    spread_vol = spread_vol_bps / 10000.0
    cov_matrix = np.array([
        [rate_vol**2, correlation * rate_vol * spread_vol],
        [correlation * rate_vol * spread_vol, spread_vol**2]
    ])
    mean = [0, 0]

    # Generate correlated shocks
    shocks = np.random.multivariate_normal(mean, cov_matrix, n_simulations)
    rate_shocks = shocks[:, 0]
    spread_shocks = shocks[:, 1]

    portfolio_pnl = np.zeros(n_simulations)

    for _, bond in portfolio_df.iterrows():
        dur = bond["mod_duration"]
        conv = bond["convexity"]
        mv = bond["market_value"]
        is_govt = bond["bond_type"] == "government"

        for s in range(n_simulations):
            dy = rate_shocks[s]
            if not is_govt:
                dy += spread_shocks[s]
            pnl = mv * (-dur * dy + 0.5 * conv * dy**2)
            portfolio_pnl[s] += pnl

    results = {}
    results["pnl_distribution"] = portfolio_pnl
    results["mean_pnl"] = np.mean(portfolio_pnl)
    results["std_pnl"] = np.std(portfolio_pnl)
    results["n_simulations"] = n_simulations

    for cl in confidence_levels:
        var_value = -np.percentile(portfolio_pnl, (1 - cl) * 100)
        losses = -portfolio_pnl
        es_value = np.mean(losses[losses >= var_value])
        results[f"var_{int(cl*100)}"] = var_value
        results[f"es_{int(cl*100)}"] = es_value

    return results


def print_var_results(hist_results: dict, mc_results: dict):
    """Pretty-print VaR/ES results."""
    print("\n  === Value at Risk & Expected Shortfall ===")
    print(f"\n  --- Historical Simulation ({len(hist_results['pnl_distribution'])} scenarios) ---")
    print(f"    Mean daily P&L:     ${hist_results['mean_pnl']:>12,.0f}")
    print(f"    P&L Std Dev:        ${hist_results['std_pnl']:>12,.0f}")
    print(f"    VaR (95%):          ${hist_results['var_95']:>12,.0f}")
    print(f"    VaR (99%):          ${hist_results['var_99']:>12,.0f}")
    print(f"    ES  (95%):          ${hist_results['es_95']:>12,.0f}")
    print(f"    ES  (99%):          ${hist_results['es_99']:>12,.0f}")

    print(f"\n  --- Monte Carlo Simulation ({mc_results['n_simulations']:,} scenarios) ---")
    print(f"    Mean daily P&L:     ${mc_results['mean_pnl']:>12,.0f}")
    print(f"    P&L Std Dev:        ${mc_results['std_pnl']:>12,.0f}")
    print(f"    VaR (95%):          ${mc_results['var_95']:>12,.0f}")
    print(f"    VaR (99%):          ${mc_results['var_99']:>12,.0f}")
    print(f"    ES  (95%):          ${mc_results['es_95']:>12,.0f}")
    print(f"    ES  (99%):          ${mc_results['es_99']:>12,.0f}")
