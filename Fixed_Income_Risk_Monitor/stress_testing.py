"""
stress_testing.py — Predefined stress scenarios for fixed-income portfolios.

Implements four scenarios:
1. Parallel rate shock (+100 bps)
2. Yield curve steepening (short end -25 bps, long end +75 bps)
3. Credit spread widening (+50 bps across the board, more for lower ratings)
4. Climate transition stress (carbon-intensive sectors and lower ratings
   receive larger spread shocks, reflecting transition risk repricing)

P&L is estimated using the duration-convexity approximation.
The climate scenario is motivated by NGFS-style transition risk frameworks
as covered in FINA4513 integrated climate risk module.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIOS = {
    "parallel_up_100": {
        "name": "Parallel Rate Shock +100 bps",
        "description": "Uniform +100 bps parallel shift in the yield curve.",
        "rate_shock_bps": 100.0,
        "spread_shock_bps": 0.0,
        "sector_spread_overrides": {},
        "rating_spread_overrides": {},
    },
    "curve_steepening": {
        "name": "Yield Curve Steepening",
        "description": (
            "Short-end rates fall 25 bps, long-end rates rise 75 bps. "
            "Bonds with TTM < 3Y benefit; longer bonds suffer."
        ),
        "rate_shock_bps": None,  # handled by TTM-dependent logic
        "spread_shock_bps": 0.0,
        "sector_spread_overrides": {},
        "rating_spread_overrides": {},
    },
    "credit_spread_widening": {
        "name": "Credit Spread Widening",
        "description": (
            "Broad credit spread widening: +50 bps for IG, +100 bps for HY. "
            "Government bonds are unaffected."
        ),
        "rate_shock_bps": 0.0,
        "spread_shock_bps": 50.0,  # base for IG
        "sector_spread_overrides": {},
        "rating_spread_overrides": {
            "AAA": 20, "AA": 35, "A": 50, "BBB": 80, "BB": 150, "B": 250,
        },
    },
    "climate_transition": {
        "name": "Climate Transition Stress",
        "description": (
            "Carbon-intensive sectors (Energy, Utilities) face larger spread "
            "shocks reflecting stranded-asset and transition risk. Lower-rated "
            "issuers in these sectors are hit hardest. Green bonds benefit "
            "from a modest tightening. Inspired by NGFS Disorderly Transition."
        ),
        "rate_shock_bps": 25.0,  # modest rate rise from policy tightening
        "spread_shock_bps": 30.0,  # base widening
        "sector_spread_overrides": {
            "Energy": 150,       # fossil fuel stranded-asset risk
            "Utilities": 100,    # transition capex pressure
            "Industrials": 60,   # moderate exposure
            "Financials": 40,    # indirect exposure via lending books
            "Technology": 20,    # low exposure
            "Healthcare": 20,    # low exposure
            "Government": 0,     # sovereign unaffected
            "Supranational": -15, # green bond tightening
        },
        "rating_spread_overrides": {
            "BBB": 120, "BB": 200, "B": 350,  # weaker credits hit harder
        },
    },
}


def _get_rate_shock(scenario: dict, ttm: float) -> float:
    """Get rate shock in decimal, possibly TTM-dependent."""
    if scenario.get("rate_shock_bps") is not None:
        return scenario["rate_shock_bps"] / 10000.0

    # Steepening: linear interpolation from -25 bps at 0Y to +75 bps at 10Y+
    if ttm <= 0:
        return -0.0025
    elif ttm >= 10:
        return 0.0075
    else:
        return (-25 + ttm * 10) / 10000.0


def _get_spread_shock(scenario: dict, sector: str, rating: str,
                       bond_type: str) -> float:
    """Get credit spread shock in decimal for a specific bond."""
    if bond_type == "government":
        return 0.0

    # Check sector override first
    sector_overrides = scenario.get("sector_spread_overrides", {})
    rating_overrides = scenario.get("rating_spread_overrides", {})

    if sector in sector_overrides:
        base_spread = sector_overrides[sector]
    elif rating in rating_overrides:
        base_spread = rating_overrides[rating]
    else:
        base_spread = scenario.get("spread_shock_bps", 0.0)

    # For climate scenario, compound sector + rating effects
    if "climate" in scenario.get("name", "").lower():
        sector_shock = sector_overrides.get(sector, 30)
        rating_shock = rating_overrides.get(rating, 30)
        # Average of sector and rating-specific shocks
        base_spread = (sector_shock + rating_shock) / 2.0

    return base_spread / 10000.0


def run_stress_scenario(portfolio_df: pd.DataFrame,
                        scenario_key: str) -> pd.DataFrame:
    """
    Run a single stress scenario on the portfolio.

    Returns a DataFrame with bond-level P&L under the scenario.
    """
    scenario = SCENARIOS[scenario_key]

    results = []
    for _, bond in portfolio_df.iterrows():
        dur = bond["mod_duration"]
        conv = bond["convexity"]
        mv = bond["market_value"]

        rate_shock = _get_rate_shock(scenario, bond["ttm_years"])
        spread_shock = _get_spread_shock(
            scenario, bond["sector"], bond["rating"], bond["bond_type"]
        )
        total_shock = rate_shock + spread_shock

        # Duration-convexity approximation
        pnl = mv * (-dur * total_shock + 0.5 * conv * total_shock**2)
        pnl_pct = pnl / mv * 100 if mv != 0 else 0

        results.append({
            "bond_id": bond["bond_id"],
            "issuer": bond["issuer"],
            "sector": bond["sector"],
            "rating": bond["rating"],
            "bond_type": bond["bond_type"],
            "market_value": mv,
            "rate_shock_bps": rate_shock * 10000,
            "spread_shock_bps": spread_shock * 10000,
            "total_shock_bps": total_shock * 10000,
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 4),
        })

    return pd.DataFrame(results)


def run_all_scenarios(portfolio_df: pd.DataFrame) -> dict:
    """Run all predefined stress scenarios."""
    all_results = {}
    for key in SCENARIOS:
        all_results[key] = run_stress_scenario(portfolio_df, key)
    return all_results


def stress_summary(scenario_results: pd.DataFrame, scenario_key: str) -> dict:
    """Summarize stress scenario results."""
    scenario = SCENARIOS[scenario_key]
    total_pnl = scenario_results["pnl"].sum()
    total_mv = scenario_results["market_value"].sum()

    # Top 5 loss contributors
    top_losers = scenario_results.nsmallest(5, "pnl")[
        ["bond_id", "issuer", "sector", "rating", "pnl", "pnl_pct"]
    ]

    # By sector
    by_sector = scenario_results.groupby("sector")["pnl"].sum().reset_index()
    by_sector.columns = ["sector", "total_pnl"]
    by_sector = by_sector.sort_values("total_pnl")

    # By rating
    by_rating = scenario_results.groupby("rating")["pnl"].sum().reset_index()
    by_rating.columns = ["rating", "total_pnl"]
    by_rating = by_rating.sort_values("total_pnl")

    return {
        "scenario_name": scenario["name"],
        "description": scenario["description"],
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl / total_mv * 100 if total_mv else 0,
        "top_losers": top_losers,
        "by_sector": by_sector,
        "by_rating": by_rating,
    }


def print_stress_results(all_results: dict, portfolio_df: pd.DataFrame):
    """Pretty-print stress test results."""
    print("\n  === Stress Test Results ===")

    for key, result_df in all_results.items():
        summary = stress_summary(result_df, key)
        print(f"\n  --- {summary['scenario_name']} ---")
        print(f"    {summary['description']}")
        print(f"    Total P&L:        ${summary['total_pnl']:>14,.0f}")
        print(f"    P&L (% of MV):     {summary['total_pnl_pct']:>8.2f}%")

        print(f"    Top 5 loss contributors:")
        for _, row in summary["top_losers"].iterrows():
            print(f"      {row['bond_id']}  {row['issuer']:<20s}  "
                  f"P&L: ${row['pnl']:>12,.0f}  ({row['pnl_pct']:>6.2f}%)")

        print(f"    Loss by sector:")
        for _, row in summary["by_sector"].iterrows():
            print(f"      {row['sector']:<18s}  P&L: ${row['total_pnl']:>12,.0f}")
