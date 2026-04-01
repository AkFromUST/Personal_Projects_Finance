"""
main.py — Fixed Income Risk Monitor

Terminal-based workflow for portfolio risk analysis.
Developed as a student project at HKUST (Computer Science + Finance).

Usage:
    python main.py              # Interactive menu
    python main.py --run-all    # Run full analysis pipeline automatically
"""

import os
import sys
import argparse

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import (
    load_portfolio, load_yield_curve, load_credit_spreads,
    load_historical_factors, portfolio_summary, print_portfolio_summary,
)
from pricing import (
    bootstrap_zero_curve, price_portfolio, portfolio_risk_summary,
    print_risk_summary,
)
from risk_metrics import (
    historical_var, monte_carlo_var, print_var_results,
)
from stress_testing import (
    run_all_scenarios, print_stress_results,
)
from hedging import (
    run_hedged_analysis, print_hedge_results,
)
from reporting import (
    plot_portfolio_composition, plot_dv01_by_maturity,
    plot_var_distribution, plot_stress_comparison,
    plot_hedge_comparison,
    export_bond_analytics, export_stress_results,
    generate_report, generate_resume_bullets,
)

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def banner():
    print("=" * 62)
    print("   Fixed Income Risk Monitor")
    print("   HKUST — Computer Science & Finance Student Project")
    print("=" * 62)


def load_all_data():
    """Load all data files and return as a dict."""
    print("\n[1/4] Loading portfolio...")
    portfolio = load_portfolio(os.path.join(DATA_DIR, "portfolio.csv"))

    print("[2/4] Loading yield curve...")
    yield_curve = load_yield_curve(os.path.join(DATA_DIR, "yield_curve.csv"))

    print("[3/4] Loading credit spreads...")
    credit_spreads = load_credit_spreads(os.path.join(DATA_DIR, "credit_spreads.csv"))

    print("[4/4] Loading historical factors...")
    historical = load_historical_factors(
        os.path.join(DATA_DIR, "historical_factors.csv"))

    return {
        "portfolio": portfolio,
        "yield_curve": yield_curve,
        "credit_spreads": credit_spreads,
        "historical": historical,
    }


def run_pricing(data: dict) -> dict:
    """Bootstrap zero curve, price bonds, compute risk measures."""
    print("\n  Bootstrapping zero curve from par yields...")
    zero_interp, tenors, zero_rates = bootstrap_zero_curve(data["yield_curve"])

    print("  Pricing bonds and computing duration/convexity/DV01...")
    data["portfolio"] = price_portfolio(
        data["portfolio"], zero_interp, data["credit_spreads"])

    risk_sum = portfolio_risk_summary(data["portfolio"])
    print_risk_summary(risk_sum)

    data["zero_interp"] = zero_interp
    data["risk_summary"] = risk_sum
    return data


def run_var(data: dict) -> dict:
    """Run Historical and Monte Carlo VaR."""
    print("\n  Running Historical Simulation VaR...")
    hist = historical_var(data["portfolio"], data["historical"])

    print("  Running Monte Carlo Simulation VaR (10,000 scenarios)...")
    mc = monte_carlo_var(data["portfolio"])

    print_var_results(hist, mc)

    data["hist_var"] = hist
    data["mc_var"] = mc
    return data


def run_stress(data: dict) -> dict:
    """Run all stress scenarios."""
    print("\n  Running stress tests...")
    all_results = run_all_scenarios(data["portfolio"])
    print_stress_results(all_results, data["portfolio"])

    data["stress_results"] = all_results
    return data


def run_hedge(data: dict) -> dict:
    """Run hedge analysis."""
    print("\n  Running hedge analysis (target duration: 2.0 years)...")
    hedge_results = run_hedged_analysis(
        data["portfolio"], data["historical"], target_duration=2.0)
    print_hedge_results(hedge_results)

    data["hedge_results"] = hedge_results
    return data


def generate_outputs(data: dict):
    """Generate all charts, CSVs, and report."""
    print("\n  Generating outputs...")

    print("\n  [Charts]")
    plot_portfolio_composition(data["portfolio"])
    plot_dv01_by_maturity(data["portfolio"])
    plot_var_distribution(data["hist_var"], data["mc_var"])
    plot_stress_comparison(data["stress_results"])
    plot_hedge_comparison(data["hedge_results"])

    print("\n  [CSV Exports]")
    export_bond_analytics(data["portfolio"])
    export_stress_results(data["stress_results"])

    print("\n  [Report]")
    generate_report(
        data["portfolio"], data["risk_summary"],
        data["hist_var"], data["mc_var"],
        data["stress_results"], data["hedge_results"],
    )

    print("\n  [Resume Bullets]")
    bullets = generate_resume_bullets()
    for i, b in enumerate(bullets, 1):
        print(f"    {i}. {b}")
    print()


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

def interactive_menu():
    """Run the terminal-based interactive menu."""
    banner()
    data = {}
    loaded = False
    priced = False
    var_done = False
    stress_done = False
    hedge_done = False

    while True:
        print("\n  ---- Menu ----")
        print("  1. Load sample portfolio")
        print("  2. Show portfolio summary")
        print("  3. Run pricing & duration analysis")
        print("  4. Run VaR / Expected Shortfall")
        print("  5. Run stress tests")
        print("  6. Run hedge analysis")
        print("  7. Generate all outputs (charts, CSVs, report)")
        print("  8. Run full pipeline (steps 1–7)")
        print("  0. Exit")

        choice = input("\n  Select option: ").strip()

        if choice == "1":
            data = load_all_data()
            loaded = True
            priced = False
            var_done = False
            stress_done = False
            hedge_done = False

        elif choice == "2":
            if not loaded:
                print("  >> Load portfolio first (option 1).")
                continue
            summaries = portfolio_summary(data["portfolio"])
            print_portfolio_summary(summaries)

        elif choice == "3":
            if not loaded:
                print("  >> Load portfolio first (option 1).")
                continue
            data = run_pricing(data)
            priced = True

        elif choice == "4":
            if not priced:
                print("  >> Run pricing first (option 3).")
                continue
            data = run_var(data)
            var_done = True

        elif choice == "5":
            if not priced:
                print("  >> Run pricing first (option 3).")
                continue
            data = run_stress(data)
            stress_done = True

        elif choice == "6":
            if not priced:
                print("  >> Run pricing first (option 3).")
                continue
            data = run_hedge(data)
            hedge_done = True

        elif choice == "7":
            if not (var_done and stress_done and hedge_done):
                print("  >> Run all analyses first (options 4, 5, 6).")
                continue
            generate_outputs(data)
            print("  All outputs saved to output/ directory.")

        elif choice == "8":
            data = load_all_data()
            loaded = True
            data = run_pricing(data)
            priced = True
            data = run_var(data)
            var_done = True
            data = run_stress(data)
            stress_done = True
            data = run_hedge(data)
            hedge_done = True
            generate_outputs(data)
            print("\n  Full pipeline complete. All outputs saved to output/.")

        elif choice == "0":
            print("  Goodbye.")
            break

        else:
            print("  >> Invalid option.")


def run_all():
    """Non-interactive: run the full pipeline."""
    banner()
    data = load_all_data()
    data = run_pricing(data)
    data = run_var(data)
    data = run_stress(data)
    data = run_hedge(data)
    generate_outputs(data)
    print("\n  Full pipeline complete. All outputs saved to output/.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fixed Income Risk Monitor — HKUST Student Project")
    parser.add_argument("--run-all", action="store_true",
                        help="Run full analysis pipeline non-interactively")
    args = parser.parse_args()

    if args.run_all:
        run_all()
    else:
        interactive_menu()
