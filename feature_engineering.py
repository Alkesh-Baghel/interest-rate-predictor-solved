"""Feature engineering helpers for the mortgage rate forecasting pipeline."""
from __future__ import annotations

import pandas as pd
from statsmodels.tsa.seasonal import STL

from features_regime import add_regime_features
from leakage_guard import apply_publication_lag


def _stl_decompose(series: pd.Series, period: int = 12) -> tuple[pd.Series, pd.Series]:
    """Run STL decomposition and return the trend and residual components."""
    interpolated = series.interpolate(limit_direction="both")
    result = STL(interpolated, period=period, robust=True).fit()
    return result.trend, result.resid


def prepare_macro_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply publication delays so training data mirrors real-time availability."""
    if df is None:
        raise ValueError("Cannot prepare features from a null DataFrame")
    df_lagged = apply_publication_lag(df)

    # Seasonal decomposition for core inflation and housing indices.
    decomposition_targets = {
        "CPI": ("CPI", "CPIAUCSL"),
        "CaseShiller": ("CaseShiller", "CSUSHPINSA", "HPI", "USSTHPI"),
    }
    for canonical, candidates in decomposition_targets.items():
        column = next((name for name in candidates if name in df_lagged.columns), None)
        if column is None:
            continue
        trend, resid = _stl_decompose(df_lagged[column])
        df_lagged[f"{column}_trend"] = trend
        df_lagged[f"{column}_resid"] = resid

    return add_regime_features(df_lagged)


def create_lag_features(df: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Expand raw macro features with lagged values and rolling statistics."""
    if lags < 1:
        raise ValueError("Number of lags must be at least 1")

    df_new = df.copy()
    lagged_frames = [df_new.shift(i).add_suffix(f"_lag_{i}") for i in range(1, lags + 1)]

    for col in df_new.columns:
        df_new[f"{col}_rolling_mean_3"] = df_new[col].rolling(window=3, min_periods=1).mean()
        df_new[f"{col}_rolling_std_3"] = (
            df_new[col].rolling(window=3, min_periods=1).std().fillna(0)
        )

    df_new["month"] = df_new.index.month
    df_new["year"] = df_new.index.year

    return pd.concat([df_new, *lagged_frames], axis=1).dropna()


__all__ = ["prepare_macro_dataframe", "create_lag_features"]
