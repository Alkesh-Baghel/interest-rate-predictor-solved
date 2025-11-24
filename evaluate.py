"""Utility helpers to evaluate and snapshot the current forecasting pipeline."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fredapi import Fred
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit

try:  # Optional plotting dependency
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - plotting is optional
    plt = None

from feature_engineering import create_lag_features, prepare_macro_dataframe
from leakage_guard import PUBLISH_LAG
from models_xgb import train_xgb_rate, train_xgb_spread
from dgs10_forecaster import fit_dgs10, predict_dgs10
from ensemble_meta import MetaEnsembleModel, fit_meta_ensemble, predict_meta_ensemble
from mortgage_calc import (
    MODEL_CACHE_FILE,
    get_ensemble_forecast,
    LSTM_AVAILABLE,
)


TARGET_COL = "Mortgage_Rate"
FRED_SERIES = {
    TARGET_COL: "MORTGAGE30US",
    "Unemployment": "UNRATE",
    "HPI": "USSTHPI",
    "CaseShiller": "CSUSHPINSA",
    "CPI": "CPIAUCSL",
    "GDP": "GDPC1",
    "CreditSpread": "BAA10Y",
    "VIX": "VIXCLS",
    "Oil": "DCOILWTICO",
    "FedFunds": "FEDFUNDS",
    "Treasury10Y": "DGS10",
    "YieldCurveSpread": "T10Y2Y",
    "AvgHourlyEarnings": "CES0500000003",
}


META_MIN_HISTORY = 18  # months of OOF pairs before fitting meta
META_LOOKBACK = 12
DGS10_LAGS = 6
BASE_MIN_OBSERVATIONS = 72  # ensure robust base fit prior to scoring
MAX_BACKTEST_STEPS = 36  # evaluate the most recent N observations

EVAL_XGB_PARAMS = {"n_estimators": 400}
EVAL_XGB_SPREAD_PARAMS = {"n_estimators": 400}


def _first_available(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for name in candidates:
        if name in df.columns:
            return name
    return None


if LSTM_AVAILABLE:
    from sklearn.preprocessing import StandardScaler
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM as KerasLSTM, Dense, Dropout

    def _train_backtest_lstm(
        X: pd.DataFrame,
        y: pd.Series,
        lookback: int = META_LOOKBACK,
        *,
        epochs: int = 30,
        batch_size: int = 32,
    ) -> Optional[Dict[str, Any]]:
        if len(X) <= lookback + 1:
            return None

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)
        y_scaled = scaler_y.fit_transform(y.to_numpy(dtype=float).reshape(-1, 1)).flatten()

        seq_X: List[np.ndarray] = []
        seq_y: List[float] = []
        for idx in range(lookback, len(X_scaled)):
            seq_X.append(X_scaled[idx - lookback : idx])
            seq_y.append(y_scaled[idx])

        if not seq_X:
            return None

        seq_X_arr = np.asarray(seq_X, dtype=np.float32)
        seq_y_arr = np.asarray(seq_y, dtype=np.float32)

        model = Sequential(
            [
                KerasLSTM(48, activation="relu", return_sequences=True, input_shape=(lookback, X.shape[1])),
                Dropout(0.2),
                KerasLSTM(32, activation="relu"),
                Dropout(0.2),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        early_stop = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
        model.fit(
            seq_X_arr,
            seq_y_arr,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop],
            shuffle=False,
        )

        return {
            "model": model,
            "scaler_X": scaler_X,
            "scaler_y": scaler_y,
            "lookback": lookback,
        }


    def _predict_backtest_lstm(artifacts: Dict[str, Any], X_recent: pd.DataFrame) -> Optional[float]:
        if not artifacts:
            return None

        model = artifacts.get("model")
        scaler_X: Optional[StandardScaler] = artifacts.get("scaler_X")
        scaler_y: Optional[StandardScaler] = artifacts.get("scaler_y")
        lookback = int(artifacts.get("lookback", META_LOOKBACK))

        if model is None or scaler_X is None or scaler_y is None:
            return None
        if len(X_recent) < lookback:
            return None

        window = X_recent.iloc[-lookback:]
        X_scaled = scaler_X.transform(window)
        seq = X_scaled.reshape(1, lookback, -1)
        y_scaled = model.predict(seq, verbose=0)[0, 0]
        y_pred = scaler_y.inverse_transform([[y_scaled]])[0, 0]
        return float(y_pred)

else:  # pragma: no cover - TensorFlow optional

    def _train_backtest_lstm(*_: Any, **__: Any) -> None:
        return None

    def _predict_backtest_lstm(*_: Any, **__: Any) -> None:
        return None


def _load_training_frame(start_date: str = "2010-01-01") -> pd.DataFrame:
    """Fetch and align macro data used for evaluation."""
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY not set in environment")

    fred = Fred(api_key=api_key)
    raw = [fred.get_series(series_id, start_date).rename(name) for name, series_id in FRED_SERIES.items()]
    df = pd.concat(raw, axis=1).resample("MS").mean().ffill().dropna()
    return prepare_macro_dataframe(df)


def _prepare_feature_matrices(df: pd.DataFrame, lags: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    df_lags = create_lag_features(df, lags)
    X = df_lags.drop(columns=[TARGET_COL])
    y = df_lags[TARGET_COL]
    return df_lags, X, y


def _generate_walk_forward_predictions(
    df_base: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    n_splits: int = 5,
) -> pd.DataFrame:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    feature_cols = list(X.columns)
    rows: list[dict[str, Any]] = []

    for train_idx, test_idx in tscv.split(X):
        valid_idx = [idx for idx in test_idx if idx + horizon < len(y)]
        if not valid_idx:
            continue

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        if len(X_train) <= horizon:
            continue

        train_frame = X_train.copy()
        train_frame[TARGET_COL] = y_train
        model = train_xgb_rate(
            train_frame,
            feature_cols=feature_cols,
            horizon=horizon,
            target_col=TARGET_COL,
        )

        X_test = X.iloc[valid_idx]
        future_indices = [idx + horizon for idx in valid_idx]
        y_future = y.iloc[future_indices]
        preds = model.predict(X_test)

        for idx_future, pred in zip(future_indices, preds):
            ts = y.index[idx_future]
            rows.append({
                "timestamp": ts,
                "prediction": float(pred),
                "actual": float(y.iloc[idx_future]),
            })

    if not rows:
        return pd.DataFrame(columns=["prediction", "actual", "residual", "yield_curve_inverted"])

    pred_df = pd.DataFrame(rows).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    pred_df.set_index("timestamp", inplace=True)
    pred_df["residual"] = pred_df["actual"] - pred_df["prediction"]

    if "yield_curve_inverted" in df_base.columns:
        regime_series = df_base.loc[pred_df.index, "yield_curve_inverted"].fillna(0)
        pred_df["yield_curve_inverted"] = regime_series.astype(int)
    else:
        pred_df["yield_curve_inverted"] = 0

    return pred_df


def _meta_walk_forward_backtest(
    df_base: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Walk-forward evaluation that mirrors the live meta-ensemble stack."""
    df_lags, X_full, y_full = _prepare_feature_matrices(df_base)
    if X_full.empty or y_full.empty:
        return pd.DataFrame()

    feature_cols = list(X_full.columns)
    spread_feature_cols = [col for col in feature_cols if col != "mortgage_spread"]
    meta_feature_candidates = [
        "mortgage_spread",
        "yield_curve_inverted",
        "cpi_vol_6m",
        "spread_momentum_3m",
        "housing_heat_yoy",
    ]
    meta_feature_cols = [col for col in meta_feature_candidates if col in X_full.columns]

    lstm_supported = bool(LSTM_AVAILABLE)

    records: List[Dict[str, Any]] = []
    history_index: List[pd.Timestamp] = []
    history_xgb: List[float] = []
    history_lstm: List[float] = []
    history_rate_path: List[float] = []
    history_aux: List[Dict[str, float]] = []
    history_actual: List[float] = []

    meta_model: Optional[MetaEnsembleModel] = None

    dgs_col = _first_available(df_base, ["DGS10", "Treasury10Y"])
    fed_col = _first_available(df_base, ["FEDFUNDS", "FedFunds"])
    curve_col = _first_available(df_base, ["T10Y2Y", "YieldCurveSpread"])

    start_idx = BASE_MIN_OBSERVATIONS
    if MAX_BACKTEST_STEPS is not None:
        start_idx = max(start_idx, len(X_full) - MAX_BACKTEST_STEPS)

    for idx in range(start_idx, len(X_full)):
        ts = X_full.index[idx]

        X_train = X_full.iloc[:idx]
        y_train = y_full.iloc[:idx]
        if len(X_train) < BASE_MIN_OBSERVATIONS:
            continue

        train_frame = X_train.copy()
        train_frame[TARGET_COL] = y_train
        try:
            xgb_rate_model = train_xgb_rate(
                train_frame,
                feature_cols,
                horizon,
                target_col=TARGET_COL,
                params=EVAL_XGB_PARAMS,
            )
            xgb_spread_model = train_xgb_spread(
                train_frame,
                spread_feature_cols,
                horizon,
                rate_col=TARGET_COL,
                params=EVAL_XGB_SPREAD_PARAMS,
            )
        except Exception as exc:
            print(f"[WARN] Base model training failed at {ts.date()} → {exc}")
            continue

        lstm_state: Optional[Dict[str, Any]] = None
        if lstm_supported:
            try:
                lstm_state = _train_backtest_lstm(X_train, y_train, lookback=META_LOOKBACK)
            except Exception as exc:
                print(f"[WARN] LSTM training failed at {ts.date()} → {exc}")
                lstm_state = None

        hist_end = X_full.index[idx - 1]
        dgs_pred = np.nan
        if dgs_col and fed_col and curve_col:
            try:
                dgs_history = df_base.loc[:hist_end, [dgs_col, fed_col, curve_col]].dropna()
            except KeyError:
                dgs_history = pd.DataFrame()

            if len(dgs_history) > DGS10_LAGS:
                renamed = dgs_history.rename(
                    columns={
                        dgs_col: "DGS10",
                        fed_col: "FEDFUNDS",
                        curve_col: "T10Y2Y",
                    }
                )
                try:
                    dgs_state = fit_dgs10(renamed, lags=DGS10_LAGS)
                    dgs_pred = float(predict_dgs10(dgs_state, renamed, horizon=1)[0])
                except Exception as exc:
                    print(f"[WARN] DGS10 forecast failed at {ts.date()} → {exc}")

        X_pred = X_full.iloc[[idx]]
        try:
            xgb_pred = float(xgb_rate_model.predict(X_pred)[0])
        except Exception as exc:
            print(f"[WARN] XGB prediction failed at {ts.date()} → {exc}")
            continue

        spread_pred = np.nan
        try:
            X_pred_spread = X_pred[spread_feature_cols]
            spread_pred = float(xgb_spread_model.predict(X_pred_spread)[0])
        except Exception as exc:
            print(f"[WARN] Spread prediction failed at {ts.date()} → {exc}")

        lstm_pred: Optional[float] = None
        if lstm_state is not None:
            try:
                X_lstm_window = X_full.iloc[: idx + 1]
                lstm_pred = _predict_backtest_lstm(lstm_state, X_lstm_window)
            except Exception as exc:
                print(f"[WARN] LSTM prediction failed at {ts.date()} → {exc}")
                lstm_pred = None

        rate_path_spread = np.nan
        if not np.isnan(dgs_pred) and not np.isnan(spread_pred):
            rate_path_spread = dgs_pred + spread_pred

        actual = float(y_full.iloc[idx])

        meta_prediction: Optional[float] = None
        meta_used = False
        if (
            meta_model is not None
            and lstm_pred is not None
            and not np.isnan(lstm_pred)
            and not np.isnan(rate_path_spread)
        ):
            try:
                aux_payload: Dict[str, float] = {}
                for col in meta_model.feature_order:
                    if col in X_pred.columns:
                        aux_payload[col] = float(X_pred.iloc[0][col])
                    elif col in df_base.columns:
                        aux_payload[col] = float(df_base.loc[ts, col])
                    else:
                        raise KeyError(col)

                aux_step = pd.DataFrame(aux_payload, index=[ts])
                rate_path_step = pd.Series([rate_path_spread], index=[ts], name="rate_path_spread")
                meta_output = predict_meta_ensemble(
                    meta_model,
                    pd.Series([xgb_pred], index=[ts], name="xgb_pred"),
                    pd.Series([lstm_pred], index=[ts], name="lstm_pred"),
                    aux_step,
                    rate_path_series=rate_path_step,
                )
                meta_prediction = float(meta_output.iloc[0])
                meta_used = True
            except Exception as exc:
                print(f"[WARN] Meta prediction failed at {ts.date()} → {exc}")
                meta_prediction = None
                meta_used = False

        fallback_candidates = [xgb_pred]
        if not np.isnan(rate_path_spread):
            fallback_candidates.append(rate_path_spread)
        if lstm_pred is not None and not np.isnan(lstm_pred):
            fallback_candidates.append(lstm_pred)

        valid_candidates = [val for val in fallback_candidates if not np.isnan(val)]
        if meta_prediction is not None:
            final_pred = meta_prediction
        elif valid_candidates:
            final_pred = float(np.mean(valid_candidates))
        else:
            final_pred = xgb_pred

        yield_curve_flag = 0
        if "yield_curve_inverted" in df_base.columns:
            yield_curve_flag = int(df_base.loc[ts, "yield_curve_inverted"])

        records.append({
            "timestamp": ts,
            "prediction": final_pred,
            "actual": actual,
            "residual": actual - final_pred,
            "yield_curve_inverted": yield_curve_flag,
            "meta_used": meta_used,
            "xgb_component": xgb_pred,
            "lstm_component": lstm_pred if lstm_pred is not None else np.nan,
            "rate_path_spread_component": rate_path_spread,
        })

        can_append_history = (
            lstm_pred is not None
            and not np.isnan(lstm_pred)
            and not np.isnan(rate_path_spread)
        )
        if not can_append_history:
            continue

        aux_dict: Dict[str, float] = {}
        missing_aux = False
        for col in meta_feature_cols:
            val = X_full.loc[ts, col]
            if pd.isna(val):
                missing_aux = True
                break
            aux_dict[col] = float(val)

        if missing_aux:
            continue

        history_index.append(ts)
        history_xgb.append(xgb_pred)
        history_lstm.append(float(lstm_pred))
        history_rate_path.append(rate_path_spread)
        history_aux.append(aux_dict)
        history_actual.append(actual)

        if MAX_BACKTEST_STEPS is not None and len(records) >= MAX_BACKTEST_STEPS:
            break

        if len(history_index) < META_MIN_HISTORY:
            continue

        hist_index = pd.Index(history_index, name="timestamp")
        xgb_hist_series = pd.Series(history_xgb, index=hist_index, name="xgb_pred")
        lstm_hist_series = pd.Series(history_lstm, index=hist_index, name="lstm_pred")
        aux_hist_df = pd.DataFrame(history_aux, index=hist_index)
        rate_path_hist_series = pd.Series(history_rate_path, index=hist_index, name="rate_path_spread")
        y_hist_series = pd.Series(history_actual, index=hist_index, name="actual")

        try:
            meta_model = fit_meta_ensemble(
                xgb_hist_series,
                lstm_hist_series,
                aux_hist_df,
                y_hist_series,
                rate_path_series=rate_path_hist_series,
            )
        except Exception as exc:
            print(f"[WARN] Meta training failed at {ts.date()} → {exc}")
            meta_model = None

    if not records:
        return pd.DataFrame()

    eval_df = pd.DataFrame(records).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    eval_df.set_index("timestamp", inplace=True)
    return eval_df


def calc_mape_by_month(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """Return monthly MAPE (%) series based on aligned actual vs predicted values."""
    aligned = pd.concat({"actual": actual, "prediction": predicted}, axis=1).dropna()
    if aligned.empty:
        return pd.Series(dtype=float)

    errors = (aligned["actual"] - aligned["prediction"]).abs() / aligned["actual"].replace(0, np.nan)
    monthly = errors.groupby(aligned.index.to_period("M")).mean() * 100
    return monthly.dropna()


def calc_mape_by_regime(
    df: pd.DataFrame,
    regime_flag_col: str = "yield_curve_inverted",
    actual_col: str = "actual",
    prediction_col: str = "prediction",
) -> pd.Series:
    """Return MAPE grouped by a regime flag (e.g., curve inversion)."""
    if regime_flag_col not in df.columns:
        raise KeyError(f"'{regime_flag_col}' not found in evaluation DataFrame")

    summary = {}
    for regime_value, group in df.groupby(df[regime_flag_col]):
        if group.empty or pd.isna(regime_value):
            continue
        errors = (group[actual_col] - group[prediction_col]).abs() / group[actual_col].replace(0, np.nan)
        try:
            key = str(int(regime_value))
        except (TypeError, ValueError):
            key = str(regime_value)
        summary[key] = float(np.nanmean(errors) * 100)

    return pd.Series(summary, dtype=float)


def residual_autocorr(residuals: pd.Series, lag: int = 1) -> float:
    """Compute lag-N autocorrelation of residuals."""
    if residuals.empty or residuals.count() <= lag:
        return float("nan")
    return float(residuals.corr(residuals.shift(lag)))


def conformal_error_radius(residuals: pd.Series, alpha: float) -> float:
    """Return the absolute residual quantile used for symmetric conformal bands."""
    if residuals.empty:
        return float("nan")
    abs_resid = residuals.abs().dropna()
    if abs_resid.empty:
        return float("nan")
    return float(np.quantile(abs_resid, 1 - alpha))


def plot_prediction_vs_actual(
    actual: pd.Series,
    predicted: pd.Series,
    output_path: Optional[Path] = None,
):
    """Plot actual vs predicted series and optionally save to disk."""
    if plt is None:
        return None

    aligned = pd.concat({"Actual": actual, "Predicted": predicted}, axis=1).dropna()
    if aligned.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    aligned.plot(ax=ax)
    ax.set_title("Actual vs Predicted Mortgage Rate")
    ax.set_ylabel("Rate (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output_path:
        output_path = Path(output_path)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    return fig


def plot_mape_over_time(mape_series: pd.Series, output_path: Optional[Path] = None):
    """Plot monthly MAPE and optionally save the chart."""
    if plt is None or mape_series.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 4))
    x = mape_series.index.to_timestamp()
    ax.plot(x, mape_series.values, marker="o")
    ax.set_title("Monthly MAPE")
    ax.set_ylabel("MAPE (%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        output_path = Path(output_path)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    return fig


def _compute_evaluation_summary(horizon_months: int) -> Tuple[Dict[str, Any], pd.DataFrame]:
    try:
        df_base = _load_training_frame()
    except Exception as exc:  # pragma: no cover - network issues, etc.
        print(f"[WARN] Unable to load training frame for evaluation: {exc}")
        return {}, pd.DataFrame()

    eval_df = _meta_walk_forward_backtest(df_base, horizon=1)
    if eval_df.empty:
        return {}, eval_df

    overall_mape = mean_absolute_percentage_error(eval_df["actual"], eval_df["prediction"]) * 100
    last12 = eval_df.tail(12)
    last12_mape = (
        mean_absolute_percentage_error(last12["actual"], last12["prediction"]) * 100
        if len(last12) > 0 else float("nan")
    )

    monthly_mape = calc_mape_by_month(eval_df["actual"], eval_df["prediction"])
    regime_mape = (
        calc_mape_by_regime(eval_df)
        if "yield_curve_inverted" in eval_df.columns else pd.Series(dtype=float)
    )
    rho = residual_autocorr(eval_df["residual"])

    conformal_bands = {}
    for coverage, alpha in ((0.8, 0.2), (0.9, 0.1), (0.95, 0.05)):
        radius = conformal_error_radius(eval_df["residual"], alpha)
        if not np.isnan(radius):
            conformal_bands[f"{int(coverage * 100)}"] = round(radius, 4)

    summary = {
        "mape_overall": round(float(overall_mape), 2),
        "mape_last_12m": None if np.isnan(last12_mape) else round(float(last12_mape), 2),
        "mape_by_month": {str(idx): round(float(val), 2) for idx, val in monthly_mape.items()},
        "mape_by_regime": {str(idx): round(float(val), 2) for idx, val in regime_mape.items()},
        "residual_autocorr_lag1": None if np.isnan(rho) else round(rho, 4),
        "conformal_radii": conformal_bands,
        "meta_backtest": True,
    }

    return summary, eval_df


def _update_model_cache_summary(summary: Dict[str, Any]) -> None:
    if not summary:
        return

    cache_data: Dict[str, Any] = {}
    if MODEL_CACHE_FILE.exists():
        try:
            cache_data = json.loads(MODEL_CACHE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache_data = {}

    cache_data["evaluation_summary"] = summary
    cache_data["last_evaluated"] = datetime.now(UTC).isoformat()

    MODEL_CACHE_FILE.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")


def _invalidate_cached_forecast(horizon_months: int, use_ensemble: bool = True) -> None:
    """Remove cached forecasts so backtests rerun with the latest leakage guard."""
    cache_key = ("ensemble" if use_ensemble else "single") + f"_{horizon_months}m"
    if not MODEL_CACHE_FILE.exists():
        return

    try:
        cache_data = json.loads(MODEL_CACHE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return

    cache_removed = cache_data.pop(cache_key, None)
    # Legacy key used by get_xgboost_based_forecast()
    legacy_removed = cache_data.pop("forecast_data", None)

    if cache_removed is None and legacy_removed is None:
        return

    MODEL_CACHE_FILE.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")


def save_baseline_metrics(horizon_months: int = 12, *, output_dir: Path | str | None = None) -> Path:
    """Run the current forecast pipeline and persist a dated baseline snapshot.

    The snapshot captures:
    - Last training timestamp emitted by the pipeline
    - Forecast rates (and bounds) for the requested horizon
    - Core error metrics, including the current MAPE
    - A pointer to the on-disk artifacts that back the live model
    """
    _invalidate_cached_forecast(horizon_months, use_ensemble=True)
    forecast = get_ensemble_forecast(horizon_months=horizon_months, use_ensemble=True)
    if not forecast:
        raise RuntimeError("Unable to generate forecast; see logs above for details.")

    metrics: Dict[str, Any] = dict(forecast.get("metrics", {}))
    forecast_block: Dict[str, Any] = dict(forecast.get("forecast", {}))

    snapshot = {
        "captured_at": datetime.now(UTC).isoformat(),
        "horizon_months": horizon_months,
        "last_train_date": metrics.get("model_trained"),
        "metrics": {
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "mape": metrics.get("mape"),
        },
        "forecast": {
            "dates": forecast_block.get("dates", []),
            "rates": forecast_block.get("rates", []),
            "lower_bound": forecast_block.get("lower_bound"),
            "upper_bound": forecast_block.get("upper_bound"),
        },
        "publication_lags": dict(PUBLISH_LAG),
        "model_artifacts": ["model_cache.json"],
    }

    # Default to project root when no directory is provided
    if output_dir is None:
        output_dir = Path.cwd()
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d")
    out_path = output_dir / f"baseline_metrics_{stamp}.json"

    evaluation_summary, eval_frame = _compute_evaluation_summary(horizon_months)
    if evaluation_summary:
        snapshot["evaluation"] = evaluation_summary

    if eval_frame is not None and not eval_frame.empty and output_dir is not None:
        plot_prediction_vs_actual(
            eval_frame["actual"],
            eval_frame["prediction"],
            output_path=output_dir / f"prediction_vs_actual_{stamp}.png",
        )
        monthly_series = calc_mape_by_month(eval_frame["actual"], eval_frame["prediction"])
        if not monthly_series.empty:
            plot_mape_over_time(
                monthly_series,
                output_path=output_dir / f"mape_over_time_{stamp}.png",
            )

    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(snapshot, fp, indent=2)

    _update_model_cache_summary({
        **evaluation_summary,
        "horizon_months": horizon_months,
        "observations_evaluated": int(len(eval_frame)) if eval_frame is not None else 0,
    })

    print(f"Saved baseline metrics to {out_path}")
    return out_path


if __name__ == "__main__":
    save_baseline_metrics()
