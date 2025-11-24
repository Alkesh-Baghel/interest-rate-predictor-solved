"""Monthly retraining entrypoint for the mortgage rate forecasting pipeline."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import pandas as pd
from joblib import dump

from ensemble_meta import MetaEnsembleModel, fit_meta_ensemble
from evaluate import (
    _compute_evaluation_summary,
    _load_training_frame,
    _prepare_feature_matrices,
)
from models_lstm import generate_lstm_predictions, train_lstm_rate
from models_xgb import train_xgb_rate, train_xgb_spread
from mortgage_calc import MODEL_CACHE_FILE, _save_cache_metadata


TARGET_COL = "Mortgage_Rate"
DEFAULT_LAGS = 6


def _build_supervised_view(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series]:
    working = df[feature_cols + [target_col]].copy()
    working["__target__"] = working[target_col].shift(-horizon)
    supervised = working[feature_cols + ["__target__"]].dropna()
    y = supervised.pop("__target__")
    return supervised, y


def retrain(horizon_months: int = 12) -> Dict:
    """Full retraining pipeline that updates saved model artifacts."""
    model_dir = MODEL_CACHE_FILE.parent
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading macro history with publication lags + regime features...")
    df_prepared = _load_training_frame()

    print("[INFO] Building lagged feature matrices...")
    _, X_full, y_full = _prepare_feature_matrices(df_prepared, DEFAULT_LAGS)
    feature_cols = list(X_full.columns)

    training_frame = X_full.copy()
    training_frame[TARGET_COL] = y_full

    print("[INFO] Training XGBoost rate model...")
    xgb_rate_model = train_xgb_rate(
        training_frame,
        feature_cols,
        horizon_months,
        target_col=TARGET_COL,
    )

    print("[INFO] Training XGBoost spread model...")
    xgb_spread_model = train_xgb_spread(
        training_frame,
        feature_cols,
        horizon_months,
    )

    print("[INFO] Training LSTM rate model...")
    lstm_rate_artifacts: Dict = train_lstm_rate(
        training_frame,
        feature_cols,
        horizon_months,
        target_col=TARGET_COL,
    )

    supervised_X, supervised_y = _build_supervised_view(
        training_frame,
        feature_cols,
        TARGET_COL,
        horizon_months,
    )

    meta_model: Optional[MetaEnsembleModel] = None
    meta_feature_candidates = [
        "mortgage_spread",
        "yield_curve_inverted",
        "cpi_vol_6m",
        "spread_momentum_3m",
        "housing_heat_yoy",
    ]

    if lstm_rate_artifacts.get("model") is not None:
        print("[INFO] Fitting meta ensemble stacker...")
        xgb_in_sample = pd.Series(
            xgb_rate_model.predict(supervised_X),
            index=supervised_X.index,
            name="xgb_pred",
        )
        lstm_in_sample = generate_lstm_predictions(training_frame, lstm_rate_artifacts)

        aux_cols = [col for col in meta_feature_candidates if col in training_frame.columns]
        if aux_cols:
            aux_features = training_frame.loc[:, aux_cols].copy()
            common_index = (
                xgb_in_sample.index
                .intersection(lstm_in_sample.index)
                .intersection(aux_features.index)
                .intersection(supervised_y.index)
            )

            if len(common_index) >= 12:
                meta_model = fit_meta_ensemble(
                    xgb_in_sample.loc[common_index],
                    lstm_in_sample.loc[common_index],
                    aux_features.loc[common_index],
                    supervised_y.loc[common_index],
                )

    print("[INFO] Saving model artifacts...")
    xgb_rate_path = model_dir / "xgb_rate_model.json"
    xgb_rate_model.save_model(str(xgb_rate_path))

    xgb_spread_path = model_dir / "xgb_spread_model.json"
    xgb_spread_model.save_model(str(xgb_spread_path))

    lstm_rate_path: Optional[str] = None
    lstm_model = lstm_rate_artifacts.get("model")
    if lstm_model is not None:
        lstm_rate_path = str(model_dir / "lstm_rate_model.h5")
        lstm_model.save(lstm_rate_path, include_optimizer=False)

    meta_model_path: Optional[str] = None
    if meta_model is not None:
        meta_model_path = str(model_dir / "meta_ensemble_model.joblib")
        dump(meta_model, meta_model_path)

    print("[INFO] Running evaluation summary...")
    evaluation_summary, _ = _compute_evaluation_summary(horizon_months)

    cache_payload = {
        "horizon_months": horizon_months,
        "models": {
            "xgboost_rate": {
                "feature_cols": feature_cols,
                "target": TARGET_COL,
            },
            "xgboost_spread": {
                "feature_cols": feature_cols,
                "target": "mortgage_spread",
            },
            "lstm_rate": {
                "feature_cols": feature_cols,
                "lookback": int(lstm_rate_artifacts.get("lookback", 12)),
            },
            "meta_ensemble": {
                "feature_order": meta_model.feature_order if meta_model else [],
            },
        },
        "artifacts": {
            "xgb_rate_model": str(xgb_rate_path),
            "xgb_spread_model": str(xgb_spread_path),
            "lstm_rate_model": lstm_rate_path,
            "meta_ensemble_model": meta_model_path,
        },
        "evaluation_summary": evaluation_summary,
    }

    _save_cache_metadata(cache_payload)

    print("[INFO] Retraining complete.")
    return cache_payload


if __name__ == "__main__":
    retrain()
