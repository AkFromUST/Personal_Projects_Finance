"""
hedging.py — Simple duration hedge using an interest rate swap proxy.

Models a pay-fixed interest rate swap as a hedging instrument:
- The swap has a notional, fixed rate, and duration
- Adding a pay-fixed swap reduces portfolio duration (short duration)
- The user can specify a target duration or let the tool suggest one

After applying the hedge, we recompute VaR and stress P&L
to demonstrate hedged vs unhedged risk profiles.

This is a simplified hedge model suitable for a student project.
A real trading desk would use exact swap DV01, multiple tenors,
and consider cross-gamma and basis risk.
"""

import numpy as np
import pandas as pd
from risk_metrics import historical_var, monte_carlo_var
from stress_testing import run_stress_scenario, stress_summary, SCENARIOS


# ---------------------------------------------------------------------------
# Swap proxy parameters
# ---------------------------------------------------------------------------

DEFAULT_SWAP = {
    "tenor_years": 5,
    "fixed_rate": 0.045,  # 4.5% pay-fixed
    "mod_duration": 4.2,  # approximate duration of a 5Y swap
    "convexity": 22.0,    # approximate convexity
}


def compute_hedge_notional(portfolio_df: pd.DataFrame,
                           target_duration: float = 2.0,
                           swap_params: dict = None) -> dict:
    """
    Compute the notional of a pay-fixed swap needed to bring
    portfolio duration to the target.

    Logic:
        Portfolio DV01 + Swap DV01 = Target DV01
        Swap DV01 = -swap_duration * notional * 0.0001
        Notional = (Current DV01 - Target DV01) / (swap_duration * 0.0001)
    """
    if swap_params is None:
        swap_params = DEFAULT_SWAP

    total_mv = portfolio_df["market_value"].sum()
    total_dv01 = portfolio_df["position_dv01"].sum()
    w = portfolio_df["market_value"] / total_mv
    current_dur = (portfolio_df["mod_duration"] * w).sum()

    # Target DV01 = target_duration * total_mv * 0.0001
    target_dv01 = target_duration * total_mv * 0.0001
    dv01_reduction = total_dv01 - target_dv01

    swap_dur = swap_params["mod_duration"]
    # Swap DV01 per $1 notional = swap_dur * 0.0001
    swap_notional = dv01_reduction / (swap_dur * 0.0001)

    hedged_dv01 = total_dv01 - swap_notional * swap_dur * 0.0001

    return {
        "current_duration": round(current_dur, 2),
        "target_duration": target_duration,
        "current_dv01": round(total_dv01, 0),
        "target_dv01": round(target_dv01, 0),
        "swap_notional": round(swap_notional, 0),
        "swap_tenor": swap_params["tenor_years"],
        "swap_duration": swap_dur,
        "hedged_dv01": round(hedged_dv01, 0),
        "hedged_duration": round(target_duration, 2),
    }


def apply_hedge_to_portfolio(portfolio_df: pd.DataFrame,
                             hedge_info: dict,
                             swap_params: dict = None) -> pd.DataFrame:
    """
    Create a modified portfolio DataFrame that includes the swap
    as a synthetic position for risk computation.
    """
    if swap_params is None:
        swap_params = DEFAULT_SWAP

    # Create a swap row (treated as a short-duration position)
    swap_row = {
        "bond_id": "SWAP_HEDGE",
        "issuer": "IRS Hedge",
        "sector": "Derivatives",
        "rating": "AAA",
        "currency": "USD",
        "coupon_rate": swap_params["fixed_rate"],
        "maturity_date": pd.Timestamp.now() + pd.DateOffset(
            years=swap_params["tenor_years"]),
        "face_value": abs(hedge_info["swap_notional"]),
        "position_size": abs(hedge_info["swap_notional"]),
        "market_price": 100.0,
        "bond_type": "government",  # no credit spread
        "ttm_years": swap_params["tenor_years"],
        "maturity_bucket": "2–5Y",
        "market_value": abs(hedge_info["swap_notional"]),
        # Negative duration: pay-fixed swap is short duration
        "mod_duration": -swap_params["mod_duration"],
        "convexity": swap_params["convexity"],
        "dv01": swap_params["mod_duration"] * 0.0001 * abs(hedge_info["swap_notional"]),
        "position_dv01": -(swap_params["mod_duration"] * 0.0001
                           * abs(hedge_info["swap_notional"])),
        "mac_duration": -swap_params["mod_duration"],
        "model_price": 100.0,
        "credit_spread_bps": 0.0,
    }

    hedged_df = pd.concat(
        [portfolio_df, pd.DataFrame([swap_row])],
        ignore_index=True
    )
    return hedged_df


def run_hedged_analysis(portfolio_df: pd.DataFrame,
                        historical_df: pd.DataFrame,
                        target_duration: float = 2.0) -> dict:
    """
    Full hedged vs unhedged comparison:
    1. Compute hedge parameters
    2. Apply hedge
    3. Compare VaR, ES, and stress P&L
    """
    hedge_info = compute_hedge_notional(portfolio_df, target_duration)
    hedged_portfolio = apply_hedge_to_portfolio(portfolio_df, hedge_info)

    # Unhedged risk
    unhedged_hist = historical_var(portfolio_df, historical_df)
    unhedged_mc = monte_carlo_var(portfolio_df)

    # Hedged risk
    hedged_hist = historical_var(hedged_portfolio, historical_df)
    hedged_mc = monte_carlo_var(hedged_portfolio)

    # Stress comparison
    stress_comparison = {}
    for scenario_key in SCENARIOS:
        unhedged_stress = run_stress_scenario(portfolio_df, scenario_key)
        hedged_stress = run_stress_scenario(hedged_portfolio, scenario_key)
        stress_comparison[scenario_key] = {
            "unhedged_pnl": unhedged_stress["pnl"].sum(),
            "hedged_pnl": hedged_stress["pnl"].sum(),
            "reduction_pct": (
                (1 - abs(hedged_stress["pnl"].sum()) /
                 max(abs(unhedged_stress["pnl"].sum()), 1)) * 100
            ),
        }

    return {
        "hedge_info": hedge_info,
        "unhedged_hist_var": unhedged_hist,
        "hedged_hist_var": hedged_hist,
        "unhedged_mc_var": unhedged_mc,
        "hedged_mc_var": hedged_mc,
        "stress_comparison": stress_comparison,
    }


def print_hedge_results(results: dict):
    """Pretty-print hedge analysis results."""
    hi = results["hedge_info"]
    print("\n  === Duration Hedge Analysis ===")
    print(f"    Current Duration:     {hi['current_duration']:>8.2f} years")
    print(f"    Target Duration:      {hi['target_duration']:>8.2f} years")
    print(f"    Current DV01:        ${hi['current_dv01']:>12,.0f}")
    print(f"    Hedged DV01:         ${hi['hedged_dv01']:>12,.0f}")
    print(f"    Swap Notional:       ${hi['swap_notional']:>12,.0f}  "
          f"({hi['swap_tenor']}Y pay-fixed)")

    print(f"\n  --- VaR Comparison (Historical) ---")
    uh = results["unhedged_hist_var"]
    hh = results["hedged_hist_var"]
    for cl in [95, 99]:
        u_var = uh[f"var_{cl}"]
        h_var = hh[f"var_{cl}"]
        red = (1 - h_var / u_var) * 100 if u_var > 0 else 0
        print(f"    VaR {cl}%:  Unhedged ${u_var:>10,.0f}  |  "
              f"Hedged ${h_var:>10,.0f}  |  Reduction: {red:>5.1f}%")

    print(f"\n  --- VaR Comparison (Monte Carlo) ---")
    um = results["unhedged_mc_var"]
    hm = results["hedged_mc_var"]
    for cl in [95, 99]:
        u_var = um[f"var_{cl}"]
        h_var = hm[f"var_{cl}"]
        red = (1 - h_var / u_var) * 100 if u_var > 0 else 0
        print(f"    VaR {cl}%:  Unhedged ${u_var:>10,.0f}  |  "
              f"Hedged ${h_var:>10,.0f}  |  Reduction: {red:>5.1f}%")

    print(f"\n  --- Stress Test Comparison ---")
    for key, comp in results["stress_comparison"].items():
        name = SCENARIOS[key]["name"]
        print(f"    {name}:")
        print(f"      Unhedged: ${comp['unhedged_pnl']:>12,.0f}  |  "
              f"Hedged: ${comp['hedged_pnl']:>12,.0f}  |  "
              f"Reduction: {comp['reduction_pct']:>5.1f}%")
