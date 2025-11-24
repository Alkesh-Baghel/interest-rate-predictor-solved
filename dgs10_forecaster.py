"""Simple ridge-based forecaster for the 10Y Treasury yield (DGS10)."""
from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _resolve_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(np.nan, index=df.index, dtype=float)


def fit_dgs10(df: pd.DataFrame, lags: int = 6) -> Dict[str, Any]:
    """Fit a ridge regression that forecasts DGS10 using its lags plus macro context."""
    if "DGS10" not in df.columns:
        raise KeyError("Expected 'DGS10' column in input DataFrame")

    fedfunds = _resolve_series(df, "FEDFUNDS")
    curve_spread = _resolve_series(df, "T10Y2Y")

    features: list[list[float]] = []
    targets: list[float] = []

    for idx in range(lags, len(df)):
        window = df["DGS10"].iloc[idx - lags : idx]
        row = list(window[::-1])
        row.extend([fedfunds.iloc[idx], curve_spread.iloc[idx]])
        if not np.any(pd.isna(row)):
            features.append(row)
            targets.append(df["DGS10"].iloc[idx])

    if not targets:
        raise ValueError("Insufficient data after lag filtering to fit DGS10 forecaster")

    X = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)

    weights = 0.97 ** (np.arange(len(y))[::-1])
    model = Ridge(alpha=0.5)
    model.fit(X, y, sample_weight=weights)

    return {"model": model, "lags": lags}


def predict_dgs10(state: Dict[str, Any], df: pd.DataFrame, horizon: int = 12) -> np.ndarray:
    """Generate iterative DGS10 forecasts using the fitted ridge model."""
    if "model" not in state or "lags" not in state:
        raise KeyError("State must include 'model' and 'lags'")

    model: Ridge = state["model"]
    lags = int(state["lags"])

    if "DGS10" not in df.columns:
        raise KeyError("Expected 'DGS10' column in input DataFrame")

    fedfunds = _resolve_series(df, "FEDFUNDS")
    curve_spread = _resolve_series(df, "T10Y2Y")

    hist = df["DGS10"].copy()
    forecasts: list[float] = []

    ff_series = fedfunds.dropna()
    last_fedfunds = float(ff_series.iloc[-1]) if not ff_series.empty else float(hist.iloc[-1])

    spread_series = curve_spread.dropna()
    last_spread = float(spread_series.iloc[-1]) if not spread_series.empty else 0.0

    for _ in range(horizon):
        if len(hist) < lags:
            raise ValueError("History is shorter than required lag count")

        lag_window = hist.iloc[-lags:][::-1]
        features = list(lag_window)
        features.extend([last_fedfunds, last_spread])

        yhat = float(model.predict([features])[0])
        forecasts.append(yhat)
        hist = pd.concat([hist, pd.Series([yhat])], ignore_index=True)

    return np.asarray(forecasts, dtype=float)


__all__ = ["fit_dgs10", "predict_dgs10"]
