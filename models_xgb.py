"""Gradient boosting training helpers for mortgage rate forecasting."""
from __future__ import annotations

from typing import Any, Dict, Sequence
import pandas as pd

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover - surfaced during runtime configuration
    raise ImportError("xgboost is required to train gradient boosting models") from exc


def _build_supervised_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare a supervised learning view of the dataset with a stepped target."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one step")

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    if target_col not in df.columns:
        raise KeyError(f"Missing target column: {target_col}")

    working = df.copy()
    working["__target__"] = working[target_col].shift(-horizon)
    supervised = working[list(feature_cols) + ["__target__"]].dropna()
    y = supervised.pop("__target__")
    return supervised, y


_DEFAULT_MONOTONE_HINTS: Dict[str, int] = {
    # Higher benchmark rates or inflation should push mortgage rates higher.
    "DGS10": 1,
    "Treasury10Y": 1,
    "FEDFUNDS": 1,
    "FedFunds": 1,
    "CPI": 1,
    "CPIAUCSL": 1,
    "CPI_trend": 1,
    "CPI_resid": 0,
    # Labour market slack tends to exert downward pressure on mortgage rates.
    "UNRATE": -1,
    "Unemployment": -1,
}


def _build_monotone_constraints(feature_cols: Sequence[str]) -> str:
    vector: list[str] = []
    for column in feature_cols:
        if column in _DEFAULT_MONOTONE_HINTS:
            direction = _DEFAULT_MONOTONE_HINTS[column]
        else:
            direction = next(
                (
                    hint
                    for key, hint in _DEFAULT_MONOTONE_HINTS.items()
                    if column.startswith(f"{key}_")
                ),
                0,
            )
        vector.append(str(direction))
    return "(" + ",".join(vector) + ")"


def _default_xgb_params() -> Dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "learning_rate": 0.035,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "n_estimators": 900,
        "reg_lambda": 1.2,
        "random_state": 42,
    }


def _train_xgb_target(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    target_col: str,
    params: Dict[str, Any] | None = None,
) -> xgb.XGBRegressor:
    X, y = _build_supervised_matrix(df, feature_cols, target_col=target_col, horizon=horizon)

    model_params = _default_xgb_params()
    if params:
        model_params.update(params)

    model_params.setdefault("monotone_constraints", _build_monotone_constraints(feature_cols))

    model = xgb.XGBRegressor(**model_params)
    model.fit(X, y, verbose=False)
    return model


def train_xgb_rate(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    target_col: str = "MORTGAGE30US",
    params: Dict[str, Any] | None = None,
) -> xgb.XGBRegressor:
    """Train an XGBoost model that forecasts the headline mortgage rate."""
    return _train_xgb_target(
        df,
        feature_cols,
        horizon,
        target_col=target_col,
        params=params,
    )


def train_xgb_spread(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    spread_col: str = "mortgage_spread",
    rate_col: str = "MORTGAGE30US",
    base_rate_col: str = "DGS10",
    params: Dict[str, Any] | None = None,
) -> xgb.XGBRegressor:
    """Train an XGBoost model to predict the mortgage spread over the 10Y Treasury."""
    working = df.copy()
    if spread_col not in working.columns:
        if rate_col not in working.columns or base_rate_col not in working.columns:
            raise KeyError(
                "Mortgage spread column not found and cannot be derived without rate/base columns",
            )
        working[spread_col] = working[rate_col] - working[base_rate_col]

    return _train_xgb_target(
        working,
        feature_cols,
        horizon,
        target_col=spread_col,
        params=params,
    )


__all__ = ["train_xgb_rate", "train_xgb_spread"]
