"""Recurrent neural network training helpers for mortgage rate forecasting."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from tensorflow import keras
except ImportError as exc:  # pragma: no cover - surfaced during runtime configuration
    raise ImportError("TensorFlow is required to train LSTM models") from exc


def _build_supervised_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series]:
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


def _build_sequences(X: np.ndarray, y: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    if lookback < 1:
        raise ValueError("Lookback window must be at least one step")
    if len(X) <= lookback:
        raise ValueError("Not enough observations to construct lookback sequences")

    seq_X: list[np.ndarray] = []
    seq_y: list[float] = []
    for idx in range(lookback, len(X)):
        seq_X.append(X[idx - lookback : idx])
        seq_y.append(y[idx])
    return np.asarray(seq_X, dtype=np.float32), np.asarray(seq_y, dtype=np.float32)


def _default_lstm_model(input_shape: tuple[int, int], units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape),
            keras.layers.LSTM(units, return_sequences=False),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def _train_lstm_target(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    target_col: str,
    lookback: int = 12,
    epochs: int = 75,
    batch_size: int = 32,
    validation_split: float = 0.2,
    verbose: int = 0,
    lstm_units: int = 64,
) -> Dict[str, Any]:
    features_df, target_series = _build_supervised_matrix(
        df,
        feature_cols,
        target_col=target_col,
        horizon=horizon,
    )

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_df)
    seq_X, seq_y = _build_sequences(features_scaled, target_series.to_numpy(dtype=float), lookback)

    model = _default_lstm_model((lookback, seq_X.shape[2]), units=lstm_units)
    model.fit(
        seq_X,
        seq_y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose,
        shuffle=False,
    )

    return {
        "model": model,
        "scaler": scaler,
        "feature_order": list(feature_cols),
        "lookback": lookback,
        "horizon": horizon,
        "target_col": target_col,
    }


def train_lstm_rate(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    target_col: str = "MORTGAGE30US",
    lookback: int = 12,
    epochs: int = 75,
    batch_size: int = 32,
    validation_split: float = 0.2,
    verbose: int = 0,
    lstm_units: int = 64,
) -> Dict[str, Any]:
    """Train an LSTM model that forecasts the headline mortgage rate."""
    return _train_lstm_target(
        df,
        feature_cols,
        horizon,
        target_col=target_col,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose,
        lstm_units=lstm_units,
    )


def train_lstm_spread(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    spread_col: str = "mortgage_spread",
    rate_col: str = "MORTGAGE30US",
    base_rate_col: str = "DGS10",
    lookback: int = 12,
    epochs: int = 75,
    batch_size: int = 32,
    validation_split: float = 0.2,
    verbose: int = 0,
    lstm_units: int = 64,
) -> Dict[str, Any]:
    """Train an LSTM model to forecast the mortgage spread over the 10Y Treasury."""
    working = df.copy()
    if spread_col not in working.columns:
        if rate_col not in working.columns or base_rate_col not in working.columns:
            raise KeyError(
                "Mortgage spread column not found and cannot be derived without rate/base columns",
            )
        working[spread_col] = working[rate_col] - working[base_rate_col]

    return _train_lstm_target(
        working,
        feature_cols,
        horizon,
        target_col=spread_col,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose,
        lstm_units=lstm_units,
    )


def generate_lstm_predictions(df: pd.DataFrame, artifacts: Dict[str, Any]) -> pd.Series:
    """Generate in-sample LSTM predictions aligned with the training target index."""
    model = artifacts.get("model")
    if model is None:
        return pd.Series(dtype=float)

    feature_cols: Sequence[str] = artifacts.get("feature_order", [])
    if not feature_cols:
        raise ValueError("LSTM artifacts missing 'feature_order'")

    horizon = artifacts.get("horizon")
    if horizon is None:
        raise ValueError("LSTM artifacts missing 'horizon'")

    target_col = artifacts.get("target_col")
    if not target_col:
        raise ValueError("LSTM artifacts missing 'target_col'")

    scaler: Optional[StandardScaler] = artifacts.get("scaler")
    if scaler is None:
        raise ValueError("LSTM artifacts missing fitted scaler")

    lookback = int(artifacts.get("lookback", 12))

    features_df, target_series = _build_supervised_matrix(
        df,
        feature_cols,
        target_col=target_col,
        horizon=horizon,
    )

    if len(features_df) <= lookback:
        return pd.Series(dtype=float)

    features_scaled = scaler.transform(features_df)

    sequences: list[np.ndarray] = []
    indices: list[int] = []
    for idx in range(lookback, len(features_scaled)):
        sequences.append(features_scaled[idx - lookback : idx])
        indices.append(idx)

    if not sequences:
        return pd.Series(dtype=float)

    seq_X = np.asarray(sequences, dtype=np.float32)
    preds = np.asarray(model.predict(seq_X, verbose=0), dtype=float).reshape(-1)

    aligned_index = target_series.iloc[indices].index
    return pd.Series(preds, index=aligned_index, name="lstm_pred")


__all__ = ["train_lstm_rate", "train_lstm_spread", "generate_lstm_predictions"]
