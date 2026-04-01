"""
pricing.py — Fixed-income pricing, yield curve bootstrapping,
              and risk measure computation.

Implements:
- Zero-curve bootstrapping from par yields (iterative bootstrap)
- Linear interpolation for arbitrary tenors
- Bond pricing via discounted cash flows
- Modified duration, Macaulay duration, convexity, DV01
- Portfolio-level aggregation of risk measures
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Yield curve bootstrapping
# ---------------------------------------------------------------------------

def bootstrap_zero_curve(yield_curve_df: pd.DataFrame) -> interp1d:
    """
    Bootstrap zero (spot) rates from par yields using iterative method.

    For each tenor T with par yield c:
        par bond pays c/2 semiannually and 1 + c/2 at maturity.
        Price = 100 (par).  Solve for z(T).

    Returns an interpolation function: tenor -> zero rate (continuous).
    """
    tenors = yield_curve_df["tenor_years"].values
    par_yields = yield_curve_df["par_yield"].values
    zero_rates = np.zeros(len(tenors))

    for i, (T, c) in enumerate(zip(tenors, par_yields)):
        if T <= 0.5:
            # For short tenors, par yield ≈ zero rate
            zero_rates[i] = c
        else:
            # Semi-annual coupon payments
            coupon = c / 2.0  # semi-annual coupon rate on $1 face
            n_periods = int(np.round(T * 2))
            payment_times = np.linspace(0.5, T, n_periods)

            # Discount known coupons using already-bootstrapped zeros
            pv_coupons = 0.0
            for t in payment_times[:-1]:
                # Interpolate zero rate for this payment time
                z_t = np.interp(t, tenors[:i+1], zero_rates[:i+1])
                pv_coupons += coupon * np.exp(-z_t * t)

            # Solve for z(T): 100 = PV(coupons) + (1 + coupon) * exp(-z_T * T)
            # => exp(-z_T * T) = (1 - pv_coupons) / (1 + coupon)
            remaining = (1.0 - pv_coupons) / (1.0 + coupon)
            if remaining > 0:
                zero_rates[i] = -np.log(remaining) / T
            else:
                zero_rates[i] = par_yields[i]  # fallback

    # Build interpolation function (linear, extrapolate flat)
    zero_interp = interp1d(
        tenors, zero_rates,
        kind="linear",
        fill_value=(zero_rates[0], zero_rates[-1]),
        bounds_error=False
    )

    return zero_interp, tenors, zero_rates


def get_discount_factor(zero_interp, t: float) -> float:
    """Compute discount factor at time t using zero curve."""
    z = float(zero_interp(t))
    return np.exp(-z * t)


# ---------------------------------------------------------------------------
# Bond pricing
# ---------------------------------------------------------------------------

def price_bond(coupon_rate: float, ttm: float, face_value: float,
               zero_interp, credit_spread: float = 0.0) -> float:
    """
    Price a bond using discounted cash flows.

    Args:
        coupon_rate: Annual coupon rate (e.g. 0.05 for 5%)
        ttm: Time to maturity in years
        face_value: Face/par value
        zero_interp: Zero curve interpolation function
        credit_spread: Credit spread in decimal (e.g. 0.006 for 60 bps)

    Returns:
        Clean price as percentage of face value.
    """
    if ttm <= 0:
        return 100.0

    semi_coupon = coupon_rate * face_value / 2.0
    n_periods = max(1, int(np.ceil(ttm * 2)))
    payment_times = np.linspace(max(0.5, ttm - (n_periods - 1) * 0.5), ttm, n_periods)
    # Ensure payment times are positive
    payment_times = payment_times[payment_times > 0]

    price = 0.0
    for i, t in enumerate(payment_times):
        z = float(zero_interp(t)) + credit_spread
        df = np.exp(-z * t)
        if i == len(payment_times) - 1:
            # Last payment: coupon + principal
            price += (semi_coupon + face_value) * df
        else:
            price += semi_coupon * df

    return price / face_value * 100.0


# ---------------------------------------------------------------------------
# Duration, convexity, DV01
# ---------------------------------------------------------------------------

def compute_risk_measures(coupon_rate: float, ttm: float, face_value: float,
                          zero_interp, credit_spread: float = 0.0,
                          yield_approx: float = None) -> dict:
    """
    Compute modified duration, Macaulay duration, convexity, and DV01.

    Uses closed-form formulas based on cash flow discounting.
    """
    if ttm <= 0:
        return {"mac_duration": 0, "mod_duration": 0, "convexity": 0, "dv01": 0}

    semi_coupon = coupon_rate * face_value / 2.0
    n_periods = max(1, int(np.ceil(ttm * 2)))
    payment_times = np.linspace(max(0.5, ttm - (n_periods - 1) * 0.5), ttm, n_periods)
    payment_times = payment_times[payment_times > 0]

    price = 0.0
    weighted_time = 0.0  # for Macaulay duration
    weighted_time_sq = 0.0  # for convexity

    for i, t in enumerate(payment_times):
        z = float(zero_interp(t)) + credit_spread
        df = np.exp(-z * t)
        if i == len(payment_times) - 1:
            cf = semi_coupon + face_value
        else:
            cf = semi_coupon

        pv_cf = cf * df
        price += pv_cf
        weighted_time += t * pv_cf
        weighted_time_sq += t * t * pv_cf

    if price <= 0:
        return {"mac_duration": 0, "mod_duration": 0, "convexity": 0, "dv01": 0}

    mac_duration = weighted_time / price
    convexity = weighted_time_sq / price

    # Approximate yield for modified duration denominator
    if yield_approx is None:
        yield_approx = float(zero_interp(ttm)) + credit_spread

    mod_duration = mac_duration / (1 + yield_approx / 2.0)  # semi-annual compounding

    # DV01 = modified duration * price * 0.0001 (for $1 face)
    price_pct = price / face_value * 100.0
    dv01 = mod_duration * (price / face_value) * 0.0001 * face_value

    return {
        "mac_duration": round(mac_duration, 4),
        "mod_duration": round(mod_duration, 4),
        "convexity": round(convexity, 4),
        "dv01": round(dv01, 2),
        "model_price": round(price / face_value * 100.0, 4),
    }


def price_portfolio(portfolio_df: pd.DataFrame, zero_interp,
                    credit_spreads_df: pd.DataFrame) -> pd.DataFrame:
    """
    Price all bonds in the portfolio and compute risk measures.
    Adds columns to the dataframe.
    """
    spread_map = dict(zip(
        credit_spreads_df["rating"],
        credit_spreads_df["spread_bps"] / 10000.0
    ))

    results = []
    for _, bond in portfolio_df.iterrows():
        spread = spread_map.get(bond["rating"], 0.006)  # default 60 bps

        # For government bonds, spread is 0
        if bond["bond_type"] == "government":
            spread = 0.0

        measures = compute_risk_measures(
            coupon_rate=bond["coupon_rate"],
            ttm=bond["ttm_years"],
            face_value=bond["face_value"],
            zero_interp=zero_interp,
            credit_spread=spread,
        )
        measures["credit_spread_bps"] = spread * 10000
        results.append(measures)

    results_df = pd.DataFrame(results)
    portfolio_df = portfolio_df.copy()
    for col in results_df.columns:
        portfolio_df[col] = results_df[col].values

    # Position-level DV01 = bond DV01 * (position_size / face_value)
    portfolio_df["position_dv01"] = (
        portfolio_df["dv01"] * portfolio_df["position_size"] / portfolio_df["face_value"]
    )

    return portfolio_df


def portfolio_risk_summary(portfolio_df: pd.DataFrame) -> dict:
    """
    Aggregate risk measures at portfolio level and by grouping.
    """
    total_mv = portfolio_df["market_value"].sum()
    total_dv01 = portfolio_df["position_dv01"].sum()

    # Weighted average duration (weighted by market value)
    w = portfolio_df["market_value"] / total_mv
    wav_mod_dur = (portfolio_df["mod_duration"] * w).sum()
    wav_convexity = (portfolio_df["convexity"] * w).sum()

    summary = {
        "total_market_value": total_mv,
        "total_dv01": total_dv01,
        "weighted_avg_mod_duration": wav_mod_dur,
        "weighted_avg_convexity": wav_convexity,
    }

    # By rating
    by_rating = portfolio_df.groupby("rating").agg(
        market_value=("market_value", "sum"),
        total_dv01=("position_dv01", "sum"),
        avg_mod_duration=("mod_duration", "mean"),
        count=("bond_id", "count"),
    ).reset_index()

    # By sector
    by_sector = portfolio_df.groupby("sector").agg(
        market_value=("market_value", "sum"),
        total_dv01=("position_dv01", "sum"),
        avg_mod_duration=("mod_duration", "mean"),
        count=("bond_id", "count"),
    ).reset_index()

    # By maturity bucket
    by_maturity = portfolio_df.groupby("maturity_bucket").agg(
        market_value=("market_value", "sum"),
        total_dv01=("position_dv01", "sum"),
        avg_mod_duration=("mod_duration", "mean"),
        count=("bond_id", "count"),
    ).reset_index()

    summary["by_rating"] = by_rating
    summary["by_sector"] = by_sector
    summary["by_maturity"] = by_maturity

    return summary


def print_risk_summary(summary: dict):
    """Pretty-print portfolio risk summary."""
    print(f"\n  === Portfolio Risk Summary ===")
    print(f"    Total Market Value:       ${summary['total_market_value']:>14,.0f}")
    print(f"    Total DV01:               ${summary['total_dv01']:>14,.0f}")
    print(f"    Wtd Avg Mod Duration:      {summary['weighted_avg_mod_duration']:>8.2f} years")
    print(f"    Wtd Avg Convexity:         {summary['weighted_avg_convexity']:>8.2f}")

    for label, key in [("Rating", "by_rating"), ("Sector", "by_sector"),
                        ("Maturity", "by_maturity")]:
        df = summary[key]
        print(f"\n  --- DV01 by {label} ---")
        for _, row in df.iterrows():
            print(f"    {row.iloc[0]:<18s}  "
                  f"DV01: ${row['total_dv01']:>10,.0f}  "
                  f"Dur: {row['avg_mod_duration']:>6.2f}  "
                  f"Bonds: {row['count']:>3.0f}")
