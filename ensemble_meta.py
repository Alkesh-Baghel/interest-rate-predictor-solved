"""Meta-ensemble stacker that blends model forecasts using macro regime signals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class MetaEnsembleModel:
    pipeline: Pipeline
    feature_order: list[str]
    base_columns: list[str] = field(default_factory=lambda: ["xgb_pred", "lstm_pred"])


def _assemble_design_matrix(
    xgb_pred_series: pd.Series,
    lstm_pred_series: pd.Series,
    aux_features_df: pd.DataFrame,
    *,
    rate_path_series: Optional[pd.Series] = None,
    feature_order: Optional[Iterable[str]] = None,
    base_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    if not xgb_pred_series.index.equals(lstm_pred_series.index):
        raise ValueError("xgb_pred_series and lstm_pred_series must share the same index")
    if rate_path_series is not None and not xgb_pred_series.index.equals(rate_path_series.index):
        raise ValueError("rate_path_series must align with prediction indices")
    if not xgb_pred_series.index.equals(aux_features_df.index):
        raise ValueError("Prediction series and aux_features_df must align on index")

    base_mapping = {
        "xgb_pred": xgb_pred_series,
        "lstm_pred": lstm_pred_series,
    }
    if rate_path_series is not None:
        base_mapping["rate_path_spread"] = rate_path_series

    base = pd.DataFrame(base_mapping)

    ordered_base_cols = list(base_columns) if base_columns is not None else list(base_mapping.keys())
    missing_base = [col for col in ordered_base_cols if col not in base.columns]
    if missing_base:
        raise KeyError(f"Missing base predictors: {missing_base}")
    base = base[ordered_base_cols]

    features = aux_features_df.copy()
    if feature_order is not None:
        missing = [name for name in feature_order if name not in features.columns]
        if missing:
            raise KeyError(f"Missing auxiliary features: {missing}")
        features = features[list(feature_order)]

    return pd.concat([base, features], axis=1)


def fit_meta_ensemble(
    xgb_pred_series: pd.Series,
    lstm_pred_series: pd.Series,
    aux_features_df: pd.DataFrame,
    y_true: pd.Series,
    *,
    rate_path_series: Optional[pd.Series] = None,
    alphas: Iterable[float] | None = None,
) -> MetaEnsembleModel:
    """Train a ridge regression stacker that blends XGB and LSTM forecasts."""
    if not y_true.index.equals(xgb_pred_series.index):
        raise ValueError("Observed target series must align with prediction timestamps")
    if rate_path_series is not None and not y_true.index.equals(rate_path_series.index):
        raise ValueError("rate_path_series must align with observed target timestamps")

    feature_order = list(aux_features_df.columns)
    base_columns = ["xgb_pred", "lstm_pred"]
    if rate_path_series is not None:
        base_columns.append("rate_path_spread")

    X = _assemble_design_matrix(
        xgb_pred_series,
        lstm_pred_series,
        aux_features_df,
        rate_path_series=rate_path_series,
        feature_order=feature_order,
        base_columns=base_columns,
    )
    y = y_true.to_numpy(dtype=float)

    search_alphas = np.logspace(-4, 4, num=20) if alphas is None else np.asarray(list(alphas))
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=search_alphas)),
        ]
    )
    pipeline.fit(X, y)

    return MetaEnsembleModel(pipeline=pipeline, feature_order=feature_order, base_columns=base_columns)


def predict_meta_ensemble(
    model: MetaEnsembleModel,
    xgb_pred_series: pd.Series,
    lstm_pred_series: pd.Series,
    aux_features_df: pd.DataFrame,
    *,
    rate_path_series: Optional[pd.Series] = None,
) -> pd.Series:
    """Blend component forecasts using the trained meta ensemble."""
    base_columns = getattr(model, "base_columns", ["xgb_pred", "lstm_pred"])
    X = _assemble_design_matrix(
        xgb_pred_series,
        lstm_pred_series,
        aux_features_df,
        rate_path_series=rate_path_series,
        feature_order=model.feature_order,
        base_columns=base_columns,
    )
    predictions = model.pipeline.predict(X)
    return pd.Series(predictions, index=xgb_pred_series.index, name="meta_forecast")


__all__ = ["MetaEnsembleModel", "fit_meta_ensemble", "predict_meta_ensemble"]
