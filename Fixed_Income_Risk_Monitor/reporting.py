"""
reporting.py — Chart generation, CSV exports, and markdown report.

Generates:
- 4+ PNG charts (composition, DV01, VaR distribution, stress comparison)
- Bond-level analytics CSV
- Stress test results CSV
- Markdown risk report with methodology, findings, and limitations
- Resume bullet points
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_portfolio_composition(portfolio_df: pd.DataFrame):
    """Pie chart of portfolio by sector and bar chart by rating."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # By sector (pie)
    sector_mv = portfolio_df.groupby("sector")["market_value"].sum()
    colors = plt.cm.Set3(np.linspace(0, 1, len(sector_mv)))
    axes[0].pie(sector_mv, labels=sector_mv.index, autopct="%1.1f%%",
                colors=colors, startangle=90)
    axes[0].set_title("Portfolio by Sector (Market Value)", fontsize=12, fontweight="bold")

    # By rating (bar)
    rating_order = ["AAA", "AA", "A", "BBB", "BB", "B"]
    rating_mv = portfolio_df.groupby("rating")["market_value"].sum().reindex(
        [r for r in rating_order if r in portfolio_df["rating"].values])
    bars = axes[1].bar(rating_mv.index, rating_mv.values / 1e6,
                       color=["#2ecc71", "#27ae60", "#f39c12",
                              "#e67e22", "#e74c3c", "#c0392b"][:len(rating_mv)])
    axes[1].set_title("Portfolio by Rating (Market Value)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Market Value ($M)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.1f}M"))

    for bar, val in zip(bars, rating_mv.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"${val/1e6:.1f}M", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "portfolio_composition.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
    return path


def plot_dv01_by_maturity(portfolio_df: pd.DataFrame):
    """Bar chart of DV01 by maturity bucket."""
    ensure_output_dir()

    bucket_order = ["0–2Y", "2–5Y", "5–10Y", "10Y+"]
    dv01_by_mat = portfolio_df.groupby("maturity_bucket")["position_dv01"].sum()
    dv01_by_mat = dv01_by_mat.reindex(
        [b for b in bucket_order if b in dv01_by_mat.index])

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3498db", "#2980b9", "#1abc9c", "#16a085"]
    bars = ax.bar(dv01_by_mat.index, dv01_by_mat.values,
                  color=colors[:len(dv01_by_mat)])
    ax.set_title("Portfolio DV01 by Maturity Bucket", fontsize=13, fontweight="bold")
    ax.set_ylabel("DV01 ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.0f}"))

    for bar, val in zip(bars, dv01_by_mat.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"${val:,.0f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "dv01_by_maturity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
    return path


def plot_var_distribution(hist_results: dict, mc_results: dict):
    """Histogram of P&L distributions from Historical and MC VaR."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, results, title in [
        (axes[0], hist_results, "Historical Simulation"),
        (axes[1], mc_results, "Monte Carlo Simulation"),
    ]:
        pnl = results["pnl_distribution"] / 1000  # in $K
        ax.hist(pnl, bins=50, color="#3498db", alpha=0.7, edgecolor="white")

        # VaR lines
        var95 = -results["var_95"] / 1000
        var99 = -results["var_99"] / 1000
        ax.axvline(var95, color="#e74c3c", linestyle="--", linewidth=1.5,
                    label=f"VaR 95%: ${results['var_95']:,.0f}")
        ax.axvline(var99, color="#c0392b", linestyle="-", linewidth=2,
                    label=f"VaR 99%: ${results['var_99']:,.0f}")

        ax.set_title(f"{title} – P&L Distribution", fontsize=12, fontweight="bold")
        ax.set_xlabel("Daily P&L ($K)")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"${x:,.0f}K"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "var_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
    return path


def plot_stress_comparison(all_stress_results: dict):
    """Bar chart comparing P&L across all stress scenarios."""
    ensure_output_dir()
    from stress_testing import SCENARIOS

    short_names = {
        "parallel_up_100": "Parallel\n+100 bps",
        "curve_steepening": "Curve\nSteepening",
        "credit_spread_widening": "Credit Spread\nWidening",
        "climate_transition": "Climate\nTransition",
    }

    names = []
    pnls = []
    for key, df in all_stress_results.items():
        names.append(short_names.get(key, key))
        pnls.append(df["pnl"].sum())

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if p < 0 else "#2ecc71" for p in pnls]
    bars = ax.bar(range(len(names)), [p / 1e6 for p in pnls], color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_title("Stress Scenario P&L Comparison", fontsize=13, fontweight="bold")
    ax.set_ylabel("Portfolio P&L ($M)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.1f}M"))

    for bar, val in zip(bars, pnls):
        # Place label inside the bar for negative values
        y_pos = bar.get_height() / 2
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"${val/1e6:,.2f}M", ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "stress_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
    return path


def plot_hedge_comparison(hedge_results: dict):
    """Bar chart: unhedged vs hedged VaR and stress losses."""
    ensure_output_dir()
    from stress_testing import SCENARIOS

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # VaR comparison
    labels = ["Hist VaR 95%", "Hist VaR 99%", "MC VaR 95%", "MC VaR 99%"]
    unhedged_vals = [
        hedge_results["unhedged_hist_var"]["var_95"],
        hedge_results["unhedged_hist_var"]["var_99"],
        hedge_results["unhedged_mc_var"]["var_95"],
        hedge_results["unhedged_mc_var"]["var_99"],
    ]
    hedged_vals = [
        hedge_results["hedged_hist_var"]["var_95"],
        hedge_results["hedged_hist_var"]["var_99"],
        hedge_results["hedged_mc_var"]["var_95"],
        hedge_results["hedged_mc_var"]["var_99"],
    ]

    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w/2, [v/1000 for v in unhedged_vals], w,
                label="Unhedged", color="#e74c3c", alpha=0.8)
    axes[0].bar(x + w/2, [v/1000 for v in hedged_vals], w,
                label="Hedged", color="#2ecc71", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_title("VaR: Unhedged vs Hedged", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("VaR ($K)")
    axes[0].legend()
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.0f}K"))

    # Stress comparison
    short_names = {
        "parallel_up_100": "Parallel\n+100 bps",
        "curve_steepening": "Curve\nSteepening",
        "credit_spread_widening": "Credit Spread\nWidening",
        "climate_transition": "Climate\nTransition",
    }
    stress_labels = []
    unhedged_stress = []
    hedged_stress = []
    for key, comp in hedge_results["stress_comparison"].items():
        stress_labels.append(short_names.get(key, key))
        unhedged_stress.append(abs(comp["unhedged_pnl"]) / 1e6)
        hedged_stress.append(abs(comp["hedged_pnl"]) / 1e6)

    x2 = np.arange(len(stress_labels))
    axes[1].bar(x2 - w/2, unhedged_stress, w,
                label="Unhedged", color="#e74c3c", alpha=0.8)
    axes[1].bar(x2 + w/2, hedged_stress, w,
                label="Hedged", color="#2ecc71", alpha=0.8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(stress_labels, fontsize=9)
    axes[1].set_title("Stress Loss: Unhedged vs Hedged",
                       fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Absolute Loss ($M)")
    axes[1].legend()
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.1f}M"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "hedge_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# CSV exports
# ---------------------------------------------------------------------------

def export_bond_analytics(portfolio_df: pd.DataFrame):
    """Export bond-level analytics to CSV."""
    ensure_output_dir()
    cols = [
        "bond_id", "issuer", "sector", "rating", "bond_type",
        "coupon_rate", "ttm_years", "market_value",
        "model_price", "mod_duration", "mac_duration",
        "convexity", "dv01", "position_dv01", "credit_spread_bps",
    ]
    export_cols = [c for c in cols if c in portfolio_df.columns]
    out = portfolio_df[export_cols].copy()
    path = os.path.join(OUTPUT_DIR, "bond_analytics.csv")
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved: {path}")
    return path


def export_stress_results(all_stress_results: dict):
    """Export stress test results to CSV."""
    ensure_output_dir()
    from stress_testing import SCENARIOS

    frames = []
    for key, df in all_stress_results.items():
        df_copy = df.copy()
        df_copy["scenario"] = SCENARIOS[key]["name"]
        frames.append(df_copy)

    combined = pd.concat(frames, ignore_index=True)
    path = os.path.join(OUTPUT_DIR, "stress_results.csv")
    combined.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def generate_report(portfolio_df: pd.DataFrame,
                    risk_summary: dict,
                    hist_var: dict, mc_var: dict,
                    all_stress: dict, hedge_results: dict) -> str:
    """Generate a markdown risk report."""
    ensure_output_dir()
    from stress_testing import SCENARIOS, stress_summary

    total_mv = portfolio_df["market_value"].sum()

    report = []
    report.append("# Fixed Income Risk Monitor — Risk Report")
    report.append("")
    report.append("## 1. Purpose")
    report.append("")
    report.append(
        "This report summarizes the risk profile of a sample fixed-income portfolio "
        "comprising 20 bonds across government, corporate, and green bond sectors. "
        "The tool computes standard risk measures (duration, convexity, DV01), "
        "estimates Value at Risk and Expected Shortfall under historical and "
        "Monte Carlo simulation, applies predefined stress scenarios including "
        "a climate transition stress test, and evaluates a simple duration hedge."
    )
    report.append("")
    report.append(
        "This is an educational project built as part of coursework in Risk Management "
        "(FINA 4513) and Fixed Income Securities at HKUST. It is not intended for "
        "production use."
    )

    report.append("")
    report.append("## 2. Portfolio Overview")
    report.append("")
    report.append(f"- **Number of bonds:** {len(portfolio_df)}")
    report.append(f"- **Total market value:** ${total_mv:,.0f}")
    report.append(f"- **Weighted avg modified duration:** "
                  f"{risk_summary['weighted_avg_mod_duration']:.2f} years")
    report.append(f"- **Total portfolio DV01:** ${risk_summary['total_dv01']:,.0f}")
    report.append(f"- **Bond types:** Government, Corporate, Green Bond")
    report.append(f"- **Sectors:** {', '.join(sorted(portfolio_df['sector'].unique()))}")
    report.append(f"- **Ratings:** {', '.join(sorted(portfolio_df['rating'].unique()))}")

    report.append("")
    report.append("## 3. Methodology")
    report.append("")
    report.append("### Bond Pricing")
    report.append("- Discounted cash flow pricing with semi-annual coupons")
    report.append("- Zero curve bootstrapped from par yields using iterative method")
    report.append("- Linear interpolation for intermediate tenors")
    report.append("- Credit spreads added by rating bucket")
    report.append("")
    report.append("### Risk Measures")
    report.append("- **Modified Duration:** First-order price sensitivity to yield changes")
    report.append("- **Convexity:** Second-order correction for large yield moves")
    report.append("- **DV01:** Dollar value of a 1 basis point yield change")
    report.append("")
    report.append("### VaR and Expected Shortfall")
    report.append(
        "- **Historical Simulation:** Uses 252 synthetic daily factor changes "
        "(rate and spread shocks) to generate P&L scenarios"
    )
    report.append(
        "- **Monte Carlo Simulation:** Generates 10,000 correlated rate and spread "
        "shocks from a bivariate normal distribution (daily vol: rates ~3 bps, "
        "spreads ~2 bps, correlation 0.4)"
    )
    report.append(
        "- P&L estimated via duration-convexity approximation: "
        "ΔP ≈ -D × Δy × MV + 0.5 × C × (Δy)² × MV"
    )

    report.append("")
    report.append("## 4. Key Findings")
    report.append("")
    report.append("### VaR and Expected Shortfall")
    report.append("")
    report.append("| Metric | Historical | Monte Carlo |")
    report.append("|--------|-----------|-------------|")
    report.append(f"| VaR 95% | ${hist_var['var_95']:,.0f} | ${mc_var['var_95']:,.0f} |")
    report.append(f"| VaR 99% | ${hist_var['var_99']:,.0f} | ${mc_var['var_99']:,.0f} |")
    report.append(f"| ES 95% | ${hist_var['es_95']:,.0f} | ${mc_var['es_95']:,.0f} |")
    report.append(f"| ES 99% | ${hist_var['es_99']:,.0f} | ${mc_var['es_99']:,.0f} |")

    report.append("")
    report.append("### Stress Test Results")
    report.append("")
    report.append("| Scenario | Total P&L | P&L (% MV) |")
    report.append("|----------|----------|------------|")
    for key, df in all_stress.items():
        ss = stress_summary(df, key)
        report.append(
            f"| {ss['scenario_name']} | ${ss['total_pnl']:,.0f} | "
            f"{ss['total_pnl_pct']:.2f}% |"
        )

    report.append("")
    report.append(
        "The climate transition scenario reveals concentrated losses in Energy "
        "and Utilities sectors, consistent with stranded-asset risk under a "
        "disorderly transition. Lower-rated issuers in carbon-intensive sectors "
        "experience the largest spread shocks."
    )

    report.append("")
    report.append("### Hedging Impact")
    report.append("")
    hi = hedge_results["hedge_info"]
    report.append(
        f"A pay-fixed {hi['swap_tenor']}Y interest rate swap with notional "
        f"${hi['swap_notional']:,.0f} reduces portfolio modified duration from "
        f"{hi['current_duration']:.2f} to {hi['target_duration']:.2f} years."
    )
    report.append("")

    uh = hedge_results["unhedged_hist_var"]
    hh = hedge_results["hedged_hist_var"]
    report.append("| Metric | Unhedged | Hedged | Reduction |")
    report.append("|--------|---------|--------|-----------|")
    for cl in [95, 99]:
        u = uh[f"var_{cl}"]
        h = hh[f"var_{cl}"]
        r = (1 - h / u) * 100 if u > 0 else 0
        report.append(f"| Hist VaR {cl}% | ${u:,.0f} | ${h:,.0f} | {r:.1f}% |")

    report.append("")
    report.append("## 5. Assumptions and Limitations")
    report.append("")
    report.append("- **Synthetic data:** All portfolio and market data is fabricated "
                  "for educational purposes.")
    report.append("- **Simplified pricing:** Bond pricing uses a bootstrapped zero curve "
                  "with linear interpolation; does not model accrued interest, "
                  "day-count conventions, or optionality.")
    report.append("- **Duration-convexity approximation:** P&L estimation ignores "
                  "higher-order terms, cross-gamma, and basis risk.")
    report.append("- **Parallel/simple shocks:** Stress scenarios use deterministic shocks "
                  "rather than full stochastic term structure models.")
    report.append("- **Climate modeling:** The climate stress scenario uses simplified "
                  "sector-level spread shocks rather than granular issuer-level carbon "
                  "intensity data or physical risk modeling.")
    report.append("- **Hedge simplification:** The swap is modeled as a duration-equivalent "
                  "instrument; real hedging would consider tenor mismatch, basis risk, "
                  "and dynamic rebalancing.")
    report.append("- **No FX risk:** All positions assumed USD-denominated.")
    report.append("")
    report.append("## 6. Tools and Libraries")
    report.append("")
    report.append("Python 3, pandas, numpy, scipy, matplotlib")
    report.append("")
    report.append("---")
    report.append("*Generated by Fixed Income Risk Monitor — "
                  "HKUST CS + Finance Student Project*")

    report_text = "\n".join(report)
    path = os.path.join(OUTPUT_DIR, "risk_report.md")
    with open(path, "w") as f:
        f.write(report_text)
    print(f"  Saved: {path}")
    return path


def generate_resume_bullets() -> list:
    """Generate resume-ready bullet points."""
    bullets = [
        (
            "Built a Python-based fixed-income risk monitor that prices a 20-bond "
            "portfolio via bootstrapped zero curves, computes modified duration, "
            "convexity, and DV01, and estimates Value at Risk and Expected Shortfall "
            "using both historical and Monte Carlo simulation."
        ),
        (
            "Designed and implemented four stress-testing scenarios — including a "
            "climate transition stress test applying NGFS-inspired sector-level "
            "spread shocks — quantifying portfolio losses by sector, rating, and "
            "maturity bucket."
        ),
        (
            "Modeled a duration-reducing hedge using a pay-fixed interest rate swap "
            "proxy, demonstrating measurable VaR and stress-loss reduction, and "
            "generated automated risk reports with portfolio analytics and charts."
        ),
    ]
    return bullets
