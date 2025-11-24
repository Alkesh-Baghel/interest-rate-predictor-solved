"""Regime-aware feature engineering for macroeconomic series."""
from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

# Candidate column names for each macro concept we need to derive regime features.
# We accept both FRED identifiers and the friendlier aliases used elsewhere in the
# project so this helper can run on raw or post-processed dataframes.
_COLUMN_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "mortgage_rate": ("Mortgage_Rate", "MORTGAGE30US"),
    "treasury_10y": ("Treasury10Y", "DGS10"),
    "cpi": ("CPI", "CPIAUCSL"),
    "fed_funds": ("FedFunds", "FEDFUNDS"),
    "yield_curve": ("YieldCurveSpread", "T10Y2Y"),
    "housing_index": ("CaseShiller", "CSUSHPINSA", "HPI", "USSTHPI"),
}


def _resolve_column(df: pd.DataFrame, concept: str) -> str:
    candidates = _COLUMN_CANDIDATES.get(concept, ())
    if not candidates:
        raise KeyError(f"No column candidates configured for concept '{concept}'")
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise KeyError(f"Missing required column(s) for {concept}: {candidates}")


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add macro regime and volatility indicators used by the forecasting pipeline."""
    if df is None:
        raise ValueError("Expected non-null DataFrame when computing regime features")

    enriched = df.copy()
    enriched.attrs.update(df.attrs)

    # Mortgage rate spread vs the 10-year Treasury benchmark.
    mort_col = _resolve_column(enriched, "mortgage_rate")
    ten_year_col = _resolve_column(enriched, "treasury_10y")
    enriched["mortgage_spread"] = enriched[mort_col] - enriched[ten_year_col]

    # Inflation diagnostics.
    cpi_col = _resolve_column(enriched, "cpi")
    fed_col = _resolve_column(enriched, "fed_funds")
    enriched["cpi_yoy"] = enriched[cpi_col].pct_change(12) * 100
    enriched["real_fedfunds"] = enriched[fed_col] - enriched["cpi_yoy"]

    # Yield-curve inversion flag (1 when 2s/10s spread is negative).
    yield_curve_col = _resolve_column(enriched, "yield_curve")
    enriched["yield_curve_inverted"] = (enriched[yield_curve_col] < 0).astype(int)

    # Inflation volatility (6-month rolling standard deviation of monthly CPI changes).
    enriched["cpi_vol_6m"] = enriched[cpi_col].pct_change().rolling(6).std()

    # Mortgage spread momentum to capture structural shifts in credit risk pricing.
    enriched["spread_momentum_3m"] = enriched["mortgage_spread"].diff().rolling(3).mean()

    # Housing market heat via Case-Shiller year-over-year change.
    housing_col = _resolve_column(enriched, "housing_index")
    enriched["housing_heat_yoy"] = enriched[housing_col].pct_change(12) * 100

    return enriched


__all__ = ["add_regime_features"]
