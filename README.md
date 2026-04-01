# Fixed Income Risk Monitor

A Python-based portfolio risk measurement and stress-testing tool for fixed-income portfolios. Built as a student project at HKUST (Computer Science & Finance dual degree), motivated by coursework in Risk Management (FINA 4513) and Fixed Income Securities.

## What It Does

- Loads a 20-bond portfolio from CSV (government, corporate, green bonds)
- Bootstraps a zero curve from par yields and prices bonds via discounted cash flows
- Computes modified duration, Macaulay duration, convexity, and DV01 at bond and portfolio level
- Estimates Value at Risk and Expected Shortfall using historical simulation (253 days) and Monte Carlo simulation (10,000 scenarios)
- Runs four predefined stress scenarios including a climate transition stress test
- Models a simple duration hedge using a pay-fixed interest rate swap proxy
- Exports charts, CSVs, and a markdown risk report

## Project Structure

```
fixed_income_risk_monitor/
├── main.py               # Entry point (interactive menu or --run-all)
├── data_loader.py         # Portfolio ingestion and validation
├── pricing.py             # Zero curve bootstrap, DCF pricing, duration/convexity/DV01
├── risk_metrics.py        # Historical and Monte Carlo VaR, Expected Shortfall
├── stress_testing.py      # Four stress scenarios including climate transition
├── hedging.py             # Duration hedge with IRS proxy, hedged vs unhedged comparison
├── reporting.py           # Charts (PNG), CSV exports, markdown report
├── requirements.txt
├── data/
│   ├── portfolio.csv      # 20-bond sample portfolio
│   ├── yield_curve.csv    # Par yield curve by tenor
│   ├── credit_spreads.csv # Credit spread assumptions by rating
│   └── historical_factors.csv  # 253 synthetic daily rate/spread changes
└── output/                # Generated after running (charts, CSVs, report)
```

## Setup and Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2a. Run full pipeline (non-interactive)
python main.py --run-all

# 2b. Or use the interactive menu
python main.py
```

The interactive menu lets you step through each stage:
1. Load portfolio
2. View portfolio summary
3. Run pricing and duration analysis
4. Run VaR / Expected Shortfall
5. Run stress tests
6. Run hedge analysis
7. Generate all outputs

## Output Files

After running, the `output/` directory contains:

| File | Description |
|------|-------------|
| `portfolio_composition.png` | Pie chart (sector) and bar chart (rating) |
| `dv01_by_maturity.png` | DV01 breakdown by maturity bucket |
| `var_distribution.png` | Historical and Monte Carlo P&L distributions with VaR lines |
| `stress_comparison.png` | Bar chart comparing P&L across all stress scenarios |
| `hedge_comparison.png` | Unhedged vs hedged VaR and stress losses |
| `bond_analytics.csv` | Bond-level pricing and risk measures |
| `stress_results.csv` | Bond-level P&L under each stress scenario |
| `risk_report.md` | Full methodology, findings, and limitations report |

## Key Analytics

### Pricing
- Zero curve bootstrapped iteratively from par yields (continuous compounding)
- Linear interpolation for intermediate tenors
- Semi-annual coupon bond pricing via DCF
- Credit spreads added by rating bucket (AAA: 10 bps → BBB: 120 bps)

### Risk Measures
- **Modified Duration:** −(1/P)(dP/dy), first-order rate sensitivity
- **Convexity:** (1/P)(d²P/dy²), second-order correction
- **DV01:** Dollar value of 1 bp yield change = ModDur × Price × 0.0001

### VaR / Expected Shortfall
- P&L estimated via duration-convexity approximation: ΔP ≈ −D·Δy·MV + ½·C·(Δy)²·MV
- Historical simulation uses 253 synthetic daily factor changes
- Monte Carlo generates 10,000 correlated bivariate normal shocks (ρ = 0.4)
- Both 95% and 99% confidence levels reported

### Stress Scenarios
1. **Parallel +100 bps** — uniform rate shock across the curve
2. **Curve steepening** — short end −25 bps, long end +75 bps
3. **Credit spread widening** — IG +20–80 bps, government unaffected
4. **Climate transition** — Energy/Utilities face 100–150 bps spread widening, green bonds tighten; inspired by NGFS Disorderly Transition framework

### Hedging
- Pay-fixed 5Y interest rate swap proxy (duration: 4.2 years)
- Notional sized to reduce portfolio duration from ~3.9 to 2.0 years
- Demonstrates ~32% VaR reduction and ~53% reduction in parallel rate shock loss
- Credit-only scenarios unaffected (as expected — the hedge targets rate risk only)

## Limitations

- All data is synthetic and for educational purposes only
- Pricing ignores accrued interest, day-count conventions, and embedded options
- Duration-convexity approximation omits higher-order terms and cross-gamma
- No FX risk modeling (all USD)
- Climate stress uses simplified sector-level shocks, not issuer-level carbon data
- Swap hedge is a static approximation; real hedging involves dynamic rebalancing

## Technologies

Python 3 · pandas · numpy · scipy · matplotlib

---

*HKUST — Computer Science & Finance · Student Project*
