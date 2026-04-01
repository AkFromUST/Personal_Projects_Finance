"""
data_loader.py — Portfolio ingestion and validation.

Loads bond portfolio, yield curve, credit spread, and historical factor data
from CSV files. Validates required columns and data types.
"""

import pandas as pd
import numpy as np
from datetime import datetime

REQUIRED_PORTFOLIO_COLS = [
    "bond_id", "issuer", "sector", "rating", "currency",
    "coupon_rate", "maturity_date", "face_value", "position_size",
    "market_price", "bond_type"
]

RATING_ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]


def load_portfolio(filepath: str) -> pd.DataFrame:
    """Load and validate the bond portfolio CSV."""
    df = pd.read_csv(filepath)

    missing = [c for c in REQUIRED_PORTFOLIO_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Portfolio CSV missing columns: {missing}")

    df["maturity_date"] = pd.to_datetime(df["maturity_date"])
    df["coupon_rate"] = df["coupon_rate"].astype(float)
    df["face_value"] = df["face_value"].astype(float)
    df["position_size"] = df["position_size"].astype(float)
    df["market_price"] = df["market_price"].astype(float)

    # Compute time to maturity in years from today
    today = pd.Timestamp.now()
    df["ttm_years"] = (df["maturity_date"] - today).dt.days / 365.25

    # Assign maturity buckets
    df["maturity_bucket"] = df["ttm_years"].apply(_maturity_bucket)

    # Market value = position_size * market_price / 100
    df["market_value"] = df["position_size"] * df["market_price"] / 100.0

    print(f"  Loaded {len(df)} bonds, total market value: "
          f"${df['market_value'].sum():,.0f}")

    return df


def load_yield_curve(filepath: str) -> pd.DataFrame:
    """Load yield curve data (tenor_years, par_yield)."""
    df = pd.read_csv(filepath)
    if "tenor_years" not in df.columns or "par_yield" not in df.columns:
        raise ValueError("Yield curve CSV must have 'tenor_years' and 'par_yield'.")
    df = df.sort_values("tenor_years").reset_index(drop=True)
    print(f"  Loaded yield curve with {len(df)} tenors "
          f"({df['tenor_years'].min()}Y – {df['tenor_years'].max()}Y)")
    return df


def load_credit_spreads(filepath: str) -> pd.DataFrame:
    """Load credit spread assumptions by rating."""
    df = pd.read_csv(filepath)
    if "rating" not in df.columns or "spread_bps" not in df.columns:
        raise ValueError("Credit spreads CSV must have 'rating' and 'spread_bps'.")
    print(f"  Loaded credit spreads for {len(df)} rating buckets")
    return df


def load_historical_factors(filepath: str) -> pd.DataFrame:
    """Load historical daily factor changes (rate and spread shocks)."""
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    print(f"  Loaded {len(df)} historical daily factor observations")
    return df


def portfolio_summary(df: pd.DataFrame) -> dict:
    """
    Generate portfolio summary tables by sector, rating,
    maturity bucket, and bond type.
    """
    summaries = {}

    for group_col, label in [
        ("sector", "Sector"),
        ("rating", "Rating"),
        ("maturity_bucket", "Maturity Bucket"),
        ("bond_type", "Bond Type"),
    ]:
        agg = df.groupby(group_col).agg(
            count=("bond_id", "count"),
            total_position=("position_size", "sum"),
            total_market_value=("market_value", "sum"),
        ).reset_index()
        agg["pct_of_portfolio"] = (
            agg["total_market_value"] / agg["total_market_value"].sum() * 100
        )
        summaries[label] = agg

    return summaries


def print_portfolio_summary(summaries: dict):
    """Pretty-print portfolio summary tables."""
    for label, agg in summaries.items():
        print(f"\n  --- Portfolio by {label} ---")
        for _, row in agg.iterrows():
            print(f"    {row.iloc[0]:<18s}  "
                  f"Bonds: {row['count']:>3.0f}  "
                  f"MV: ${row['total_market_value']:>14,.0f}  "
                  f"({row['pct_of_portfolio']:>5.1f}%)")


def _maturity_bucket(ttm: float) -> str:
    """Classify time-to-maturity into buckets."""
    if ttm <= 2:
        return "0–2Y"
    elif ttm <= 5:
        return "2–5Y"
    elif ttm <= 10:
        return "5–10Y"
    else:
        return "10Y+"
