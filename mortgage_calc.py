"""
mortgage_calc.py
Core logic:
- Fetch base rate from FRED + apply borrower/loan adjustments.
- Generate 2-year base-rate forecast using an XGBoost model.
"""

from datetime import date, datetime, timedelta
from typing   import Any, Dict, Tuple, Optional, List, Sequence
from pathlib  import Path
import os, certifi, json
os.environ["SSL_CERT_FILE"] = certifi.where()
import pandas as pd
import numpy as np
import xgboost as xgb
from dotenv import load_dotenv
from fredapi import Fred
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from feature_engineering import (
    prepare_macro_dataframe,
    create_lag_features,
)
from models_xgb import train_xgb_spread
from dgs10_forecaster import fit_dgs10, predict_dgs10
from ensemble_meta import (
    MetaEnsembleModel,
    fit_meta_ensemble,
    predict_meta_ensemble,
)

# Ensemble model imports
try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    print("[WARN] TensorFlow not available. LSTM model disabled.")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("[WARN] Prophet not available. Prophet model disabled.")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False
    print("[WARN] SHAP not available. Feature attribution disabled.")


# ───── env setup ───────────────────────────────────────────────
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)
# ----------------------------------------------------------------


# ───── helpers ─────────────────────────────────────────────────
def _f(val, default: float = 0.0) -> float:
    """coerce to float, swallow blanks/None/garbage"""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _monthly_payment(principal: float, annual_rate_pct: float, years: int) -> float:
    """Standard amortising-loan formula (principal + interest only)."""
    r = annual_rate_pct / 100 / 12
    n = years * 12
    return principal / n if r == 0 else principal * r / (1 - (1 + r) ** -n)


def _total_interest_paid(principal: float, monthly_payment: float, years: int) -> float:
    """Dollar interest over the full amortisation horizon."""
    return monthly_payment * years * 12 - principal


def _remaining_balance(
    principal: float,
    annual_rate_pct: float,
    years_elapsed: float,
    original_term_years: int,
) -> float:
    """Outstanding principal after a given elapsed time on an amortising loan."""
    if principal <= 0:
        return 0.0

    r = annual_rate_pct / 100 / 12
    total_payments = max(original_term_years, 0) * 12
    elapsed_payments = max(int(round(years_elapsed * 12)), 0)

    if total_payments == 0:
        return max(principal, 0.0)

    payment = _monthly_payment(principal, annual_rate_pct, max(original_term_years, 1))

    if r == 0:
        remaining = principal - payment * elapsed_payments
    else:
        remaining = principal * (1 + r) ** elapsed_payments - payment * ((1 + r) ** elapsed_payments - 1) / r

    return max(remaining, 0.0)


def calculate_refinance(form: Dict[str, Any]) -> Dict[str, Any]:
    """Compare an existing loan against a proposed refinance scenario."""

    def _float(val: Any) -> float:
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    # --- Current loan snapshot ---
    current_balance = _float(form.get("current_balance") or form.get("loan_amount"))
    current_rate = _float(form.get("current_rate"))
    original_term_years = int(_float(form.get("original_term_years") or form.get("loan_term_years") or 30))
    years_elapsed = _float(form.get("years_elapsed"))

    remaining_balance = _remaining_balance(
        principal=current_balance,
        annual_rate_pct=current_rate,
        years_elapsed=years_elapsed,
        original_term_years=original_term_years,
    )

    remaining_term_years = max(original_term_years - years_elapsed, 0.0)
    # Guard against zero remaining term when loan is near payoff
    if remaining_term_years <= 0:
        remaining_term_years = max(remaining_balance / (current_balance or 1), 0.001)

    current_monthly_payment = _monthly_payment(remaining_balance, current_rate, remaining_term_years)
    current_interest_remaining = _total_interest_paid(remaining_balance, current_monthly_payment, remaining_term_years)

    # --- Proposed refinance ---
    new_rate = _float(form.get("new_rate") or form.get("final_rate") or form.get("interest_rate"))
    new_term_years = int(_float(form.get("new_term_years") or form.get("loan_term_years") or 30))
    closing_costs = max(_float(form.get("closing_costs")), 0.0)
    total_fees = closing_costs
    cash_out_amount = _float(form.get("cash_out_amount"))

    roll_costs_into_loan = str(form.get("roll_costs_into_loan", "false")).lower() in {"true", "1", "yes", "on"}

    new_principal = remaining_balance + cash_out_amount + (total_fees if roll_costs_into_loan else 0.0)
    new_monthly_payment = _monthly_payment(new_principal, new_rate, max(new_term_years, 1))
    new_total_interest = _total_interest_paid(new_principal, new_monthly_payment, max(new_term_years, 1))

    monthly_savings = current_monthly_payment - new_monthly_payment
    upfront_cost = 0.0 if roll_costs_into_loan else total_fees

    property_value = _float(form.get("property_value"))
    new_ltv = (new_principal / property_value) if property_value else None

    lifetime_interest_savings = current_interest_remaining - new_total_interest
    net_lifetime_savings = lifetime_interest_savings - total_fees

    # --- Detailed savings schedule (month-by-month) ---
    def _build_refi_schedule() -> Dict[str, Any]:
        months: list[int] = []
        cumulative_savings: list[float] = []

        # remaining term on current loan in months
        remaining_term_months = int(round(remaining_term_years * 12))

        # start from the remaining balance snapshot
        bal_current = float(remaining_balance)
        bal_new = float(new_principal)

        # monthly rates
        r_current = (current_rate / 100.0) / 12.0 if current_rate else 0.0
        r_new = (new_rate / 100.0) / 12.0 if new_rate else 0.0

        p_current = float(current_monthly_payment)
        p_new = float(new_monthly_payment)

        # Treat all fees as an initial cost, regardless of funding source
        cum = -total_fees
        break_even_month: int | None = None
        original_payoff_month: int | None = remaining_term_months if remaining_term_months > 0 else None

        total_months = max(remaining_term_months, max(new_term_years, 1) * 12)

        for m in range(1, total_months + 1):
            # interest for current loan only while balance and term remain
            if m <= remaining_term_months and bal_current > 1e-6:
                interest_cur = bal_current * r_current
                principal_cur = max(p_current - interest_cur, 0.0)
                bal_current = max(bal_current - principal_cur, 0.0)
            else:
                interest_cur = 0.0

            # interest for new loan while balance remains
            if bal_new > 1e-6:
                interest_new = bal_new * r_new
                principal_new = max(p_new - interest_new, 0.0)
                bal_new = max(bal_new - principal_new, 0.0)
            else:
                interest_new = 0.0

            cum += interest_cur - interest_new
            months.append(m)
            cumulative_savings.append(cum)

            if break_even_month is None and cum >= 0.0:
                break_even_month = m

        final_cum = cumulative_savings[-1] if cumulative_savings else 0.0
        if final_cum < 0.0:
            break_even_month = None

        return {
            "months": months,
            "cumulative_savings": [round(v, 2) for v in cumulative_savings],
            "break_even_month": break_even_month,
            "original_payoff_month": original_payoff_month,
        }

    schedule = _build_refi_schedule()
    schedule_break_even = schedule.get("break_even_month")

    return {
        "current": {
            "balance_remaining": round(remaining_balance, 2),
            "payment": round(current_monthly_payment, 2),
            "interest_remaining": round(current_interest_remaining, 2),
            "term_months_remaining": int(round(remaining_term_years * 12)),
            "rate": round(current_rate, 3),
        },
        "refinance": {
            "loan_amount": round(new_principal, 2),
            "payment": round(new_monthly_payment, 2),
            "total_interest": round(new_total_interest, 2),
            "closing_costs_paid_now": round(upfront_cost, 2),
            "ltv": round(new_ltv, 3) if new_ltv is not None else None,
            "rate": round(new_rate, 3),
            "term_years": new_term_years,
        },
        "comparison": {
            "monthly_savings": round(monthly_savings, 2),
            # Full interest/equity savings break-even: first month cumulative_savings >= 0
            "break_even_months": float(schedule_break_even) if schedule_break_even else None,
            "lifetime_interest_savings": round(lifetime_interest_savings, 2),
            "net_lifetime_savings": round(net_lifetime_savings, 2),
            "closing_costs": round(closing_costs, 2),
        },
        "schedule": schedule,
    }


# ───── static state-transfer tax add-ons ──────────────────────
state_tax_map = {
    "AL":0.00,"AK":0.00,"AZ":0.00,"AR":0.00,"CA":0.11,"CO":0.00,"CT":0.10,"DE":0.20,
    "FL":0.10,"GA":0.10,"HI":0.20,"ID":0.00,"IL":0.05,"IN":0.00,"IA":0.00,"KS":0.00,
    "KY":0.00,"LA":0.00,"ME":0.25,"MD":0.20,"MA":0.46,"MI":0.09,"MN":0.33,"MS":0.00,
    "MO":0.00,"MT":0.00,"NE":0.00,"NV":0.13,"NH":0.75,"NJ":0.10,"NM":0.00,"NY":0.20,
    "NC":0.20,"ND":0.00,"OH":0.10,"OK":0.00,"OR":0.00,"PA":0.20,"RI":0.10,"SC":0.15,
    "SD":0.00,"TN":0.37,"TX":0.00,"UT":0.00,"VT":0.15,"VA":0.15,"WA":0.12,"WV":0.13,
    "WI":0.30,"WY":0.00,
}


# ───── base-rate fetch for today's calculator ─────────────────
def get_base_rate() -> Tuple[float, str]:
    """
    Base = 30-Year Fixed Rate Mortgage Average from FRED (series MORTGAGE30US).
    """
    try:
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("FRED_API_KEY not set")
        fred = Fred(api_key=api_key)
        m_rate = fred.get_series_latest_release("MORTGAGE30US")
        return float(m_rate.iloc[-1]), m_rate.index[-1].date().isoformat()
    except Exception as exc:
        print(f"[WARN] FRED fetch failed – {exc}; using fallback 6.50 %")
        return 6.50, str(date.today())


# ───── main calculator for today's rate ───────────────────────
def calculate_rate(form: Dict) -> Dict:
    """
    Accepts request.form or any mapping; returns dict with final_rate, etc.
    """
    pv          = _f(form.get("property_value"))
    dp          = _f(form.get("downpayment"))
    la          = _f(form.get("loan_amount"), pv - dp)
    dti         = _f(form.get("dti_ratio"))
    inc_years   = _f(form.get("income_stability_years"))
    pts         = _f(form.get("buydown_points"))
    fico        = _f(form.get("credit_score"))
    reserves    = _f(form.get("reserves_months"))
    term_years  = int(form.get("loan_term_years", 30))
    purpose     = form.get("loan_purpose", "purchase")
    state       = form.get("state", "")
    prop_type   = form.get("property_type", "primary_res")
    loc_risk    = form.get("location_risk", "medium")
    emp_type    = form.get("employment_type", "w2")
    loan_type   = form.get("loan_type", "conventional")

    base_rate, as_of = get_base_rate()
    rate = base_rate
    adj  = {}
    ltv  = 0 if pv == 0 else la / pv

    # ── many small adjustments (unchanged) ────────────────────
    if dti > 0.43: rate += 0.50; adj["DTI > 43 %"] = 0.50
    elif dti < 0.36 and dti != 0: rate -= 0.25; adj["DTI < 36 %"] = -0.25
    if ltv > 0.95: rate += 0.75; adj["LTV > 95 %"] = 0.75
    elif ltv > 0.90: rate += 0.40; adj["90–95 % LTV"] = 0.40
    elif ltv < 0.60 and ltv: rate -= 0.25; adj["LTV < 60 %"] = -0.25
    if fico >= 760: rate -= 0.25; adj["FICO ≥ 760"] = -0.25
    elif fico >= 700: adj["FICO 700–759"] = 0.00
    elif fico >= 660: rate += 0.25; adj["FICO 660–699"] = 0.25
    elif fico >= 620: rate += 0.50; adj["FICO 620–659"] = 0.50
    elif fico > 0:   rate += 0.75; adj["FICO < 620"]  = 0.75
    if purpose == "cash_out": rate += 0.375; adj["Cash-out refi"] = 0.375
    elif purpose == "investment": rate += 0.75; adj["Investment / NOO"] = 0.75
    if prop_type == "investment": rate += 0.75; adj["Investment property"] = 0.75
    elif prop_type == "second_home": rate += 0.25; adj["Second home"] = 0.25
    if loc_risk == "high": rate += 0.50; adj["High-risk location"] = 0.50
    elif loc_risk == "medium": rate += 0.20; adj["Medium-risk location"] = 0.20
    if term_years <= 15: rate -= 0.50; adj["≤15-yr term"] = -0.50
    elif term_years > 30: rate += 0.25; adj[">30-yr term"] = 0.25
    if inc_years < 2: rate += 0.25; adj["Income < 2 yrs"] = 0.25
    elif inc_years > 5: rate -= 0.15; adj["Income > 5 yrs"] = -0.15
    if pts > 0:
        rate -= pts * 0.25
        adj[f"{pts:.2f} points"] = -(pts * 0.25)
    if reserves:
        reserve_discount = min((reserves // 6) * 0.05, 0.25)
        if reserve_discount:
            rate -= reserve_discount
            adj[f"{int(reserves)} mo reserves"] = -reserve_discount
    if state in state_tax_map:
        bump = state_tax_map[state]
        rate += bump
        adj[f"State tax {state}"] = bump
    if emp_type == "self_employed":
        rate += 0.125
        adj["Self-employed"] = 0.125
    loan_adj_map = {
        "conventional":0.000,"fha":0.250,"va":-0.125,"usda":-0.050,"jumbo":0.375
    }
    overlay = loan_adj_map.get(loan_type, 0.0)
    if overlay:
        rate += overlay
        adj[f"{loan_type.upper()} program"] = overlay
    if dti > 0.43 and ltv > 0.95:
        rate += 0.25
        adj["DTI>43 % & LTV>95 %"] = 0.25

    rate = max(rate, 2.50)
    payment   = _monthly_payment(la, rate, term_years)
    total_int = _total_interest_paid(la, payment, term_years)

    return {
        "base_rate":       round(base_rate, 3),
        "final_rate":      round(rate, 3),
        "adjustments":     adj,
        "ltv":             round(ltv, 3),
        "as_of":           as_of,
        "monthly_payment": round(payment, 2),
        "total_interest":  round(total_int, 2),
    }


# ───── Model metadata cache ──────────────────────────────────
MODEL_CACHE_FILE = Path(__file__).parent / "model_cache.json"
CACHE_DURATION_HOURS = 24  # Refresh forecasts daily

def _get_cached_metadata() -> Optional[Dict]:
    """Load cached model metadata if it exists and is fresh."""
    if not MODEL_CACHE_FILE.exists():
        return None
    try:
        with open(MODEL_CACHE_FILE, 'r') as f:
            cache = json.load(f)
        cache_time = datetime.fromisoformat(cache.get("timestamp", "2000-01-01"))
        if datetime.now() - cache_time < timedelta(hours=CACHE_DURATION_HOURS):
            return cache
    except Exception as e:
        print(f"[WARN] Cache read failed: {e}")
    return None

def _save_cache_metadata(data: Dict):
    """Save model metadata to cache."""
    try:
        data["timestamp"] = datetime.now().isoformat()
        with open(MODEL_CACHE_FILE, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[WARN] Cache save failed: {e}")


def _series_is_flat(series: Sequence[float], tolerance: float = 0.01) -> bool:
    """Return True when the provided sequence has negligible variation."""
    if not series:
        return True
    arr = np.asarray(series, dtype=float)
    if arr.size <= 1:
        return True
    span = float(np.nanmax(arr) - np.nanmin(arr))
    return span < tolerance


def _augment_forecast_payload(
    payload: Dict[str, Any],
    *,
    model_label: Optional[str] = None,
    evaluation_summary: Optional[Dict[str, Any]] = None,
) -> bool:
    """Ensure forecast payload preserves legacy keys while adding new schema fields."""
    if not payload:
        return False

    updated = False

    forecast_block = payload.get("forecast")
    if isinstance(forecast_block, dict):
        if "central" not in forecast_block and "rates" in forecast_block:
            forecast_block["central"] = list(forecast_block["rates"])
            updated = True
    else:
        payload["forecast"] = {"dates": [], "rates": [], "lower_bound": [], "upper_bound": [], "central": []}
        updated = True

    if model_label is not None:
        if payload.get("model") != model_label:
            payload["model"] = model_label
            updated = True
    elif "model" not in payload:
        payload["model"] = "xgboost"
        updated = True

    drivers_block = payload.get("drivers")
    explainability_block = payload.get("explainability")
    top_features = []
    if isinstance(drivers_block, dict):
        top_features = drivers_block.get("top_features", [])

    if isinstance(explainability_block, dict):
        if "top_features" not in explainability_block:
            explainability_block["top_features"] = top_features
            updated = True
    else:
        payload["explainability"] = {"top_features": top_features}
        updated = True

    metrics_block = payload.get("metrics")
    if isinstance(metrics_block, dict):
        if evaluation_summary:
            regime = evaluation_summary.get("mape_by_regime")
            if regime is not None and metrics_block.get("regime_mape") != regime:
                metrics_block["regime_mape"] = regime
                updated = True
            last12 = evaluation_summary.get("mape_last_12m")
            if last12 is not None and metrics_block.get("last12m_mape") != last12:
                metrics_block["last12m_mape"] = last12
                updated = True

        if "regime_mape" not in metrics_block:
            metrics_block["regime_mape"] = {}
            updated = True
        if "last12m_mape" not in metrics_block:
            metrics_block["last12m_mape"] = None
            updated = True

    return updated


# ───── XGBoost forecast helpers ───────────────────────────────
def _create_lag_features(df: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Compatibility wrapper that delegates to the feature engineering module."""
    return create_lag_features(df, lags)

# ---------- Model validation and metrics -------------------------
from statsmodels.tsa.statespace.sarimax import SARIMAX

def _validate_model_performance(X: pd.DataFrame, y: pd.Series, n_splits: int = 3, horizon: int = 1) -> Dict:
    """
    Perform walk-forward validation on time series data with multi-step forecast horizon.

    Args:
        X: Feature dataframe
        y: Target series
        n_splits: Number of validation splits
        horizon: Forecast horizon in steps (1 for next month, 6 for 6 months ahead, etc.)

    Returns dict with RMSE, MAE, MAPE metrics for the specified horizon.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmse_scores, mae_scores, mape_scores = [], [], []

    for train_idx, test_idx in tscv.split(X):
        # Only use test indices where we can forecast 'horizon' steps ahead
        valid_test_idx = [idx for idx in test_idx if idx + horizon < len(y)]

        if len(valid_test_idx) == 0:
            continue

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        # For multi-step: predict horizon steps ahead
        X_test = X.iloc[valid_test_idx]
        y_test = y.iloc[[idx + horizon for idx in valid_test_idx]]

        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        model.fit(X_train, y_train, verbose=False)
        y_pred = model.predict(X_test)

        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae_scores.append(mean_absolute_error(y_test, y_pred))
        mape_scores.append(mean_absolute_percentage_error(y_test, y_pred) * 100)

    if not rmse_scores:
        # Fallback to 1-step if horizon too long
        return _validate_model_performance(X, y, n_splits, horizon=1)

    return {
        "rmse": round(float(np.mean(rmse_scores)), 4),
        "mae": round(float(np.mean(mae_scores)), 4),
        "mape": round(float(np.mean(mape_scores)), 2),
        "n_splits": len(rmse_scores),
        "horizon_validated": horizon
    }


def _train_quantile_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, xgb.XGBRegressor]:
    """
    Train models for lower and upper prediction bounds using quantile regression.
    Returns dict with 'lower' (10th percentile) and 'upper' (90th percentile) models.
    """
    models = {}

    # Lower bound (10th percentile)
    model_lower = xgb.XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.1,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_lower.fit(X, y, verbose=False)
    models['lower'] = model_lower

    # Upper bound (90th percentile)
    model_upper = xgb.XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=0.9,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_upper.fit(X, y, verbose=False)
    models['upper'] = model_upper

    return models


def _forecast_series(ts: pd.Series, steps: int) -> pd.Series:
    """1,1,1 ARIMA with constant trend – good enough for monthly macro."""
    model = SARIMAX(ts, order=(1,1,1), trend='c', enforce_stationarity=False,
                    enforce_invertibility=False)
    res   = model.fit(disp=False)
    fcast = res.forecast(steps)
    fcast.index = pd.date_range(ts.index[-1] + pd.DateOffset(months=1),
                                periods=steps, freq='MS')
    return fcast


# ---------- LSTM Model for Ensemble --------------------------------
def _train_lstm_model(X: pd.DataFrame, y: pd.Series, lookback: int = 12) -> Optional[keras.Model]:
    """
    Train LSTM model for time series forecasting.
    Returns trained model or None if LSTM not available.
    """
    if not LSTM_AVAILABLE:
        return None

    try:
        # Normalize data
        from sklearn.preprocessing import StandardScaler
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_scaled = scaler_X.fit_transform(X)
        y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

        # Create sequences for LSTM
        X_seq, y_seq = [], []
        for i in range(lookback, len(X_scaled)):
            X_seq.append(X_scaled[i-lookback:i])
            y_seq.append(y_scaled[i])

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        # Build LSTM model
        model = Sequential([
            LSTM(50, activation='relu', return_sequences=True, input_shape=(lookback, X.shape[1])),
            Dropout(0.2),
            LSTM(50, activation='relu'),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mse')

        # Train with early stopping
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        model.fit(X_seq, y_seq, epochs=100, batch_size=16, verbose=0, callbacks=[early_stop])

        # Store scalers with model for later use
        model.scaler_X = scaler_X
        model.scaler_y = scaler_y
        model.lookback = lookback

        return model
    except Exception as e:
        print(f"[WARN] LSTM training failed: {e}")
        return None


def _predict_with_lstm(model: keras.Model, X_recent: pd.DataFrame) -> Optional[float]:
    """Make prediction with LSTM model."""
    if model is None or not LSTM_AVAILABLE:
        return None

    try:
        lookback = model.lookback
        if len(X_recent) < lookback:
            return None

        # Use last 'lookback' observations
        X_seq = X_recent.iloc[-lookback:].values
        X_scaled = model.scaler_X.transform(X_seq)
        X_seq = X_scaled.reshape(1, lookback, -1)

        y_pred_scaled = model.predict(X_seq, verbose=0)[0, 0]
        y_pred = model.scaler_y.inverse_transform([[y_pred_scaled]])[0, 0]

        return float(y_pred)
    except Exception as e:
        print(f"[WARN] LSTM prediction failed: {e}")
        return None


def _predict_lstm_series(model: keras.Model, X_full: pd.DataFrame) -> pd.Series:
    """Generate in-sample predictions from the fitted LSTM model."""
    if model is None or not LSTM_AVAILABLE:
        return pd.Series(dtype=float)

    predictions: List[float] = []
    indices: List[pd.Timestamp] = []
    lookback = getattr(model, "lookback", 12)

    for idx in range(lookback, len(X_full) + 1):
        window = X_full.iloc[:idx]
        pred = _predict_with_lstm(model, window)
        if pred is not None:
            predictions.append(pred)
            indices.append(X_full.index[idx - 1])

    if not predictions:
        return pd.Series(dtype=float)

    return pd.Series(predictions, index=pd.Index(indices, name=X_full.index.name), name="lstm_pred")


def _generate_dgs10_in_sample(df: pd.DataFrame, state: Dict[str, Any]) -> pd.Series:
    """Produce in-sample DGS10 forecasts aligned with the training index."""
    if not state or "model" not in state or "lags" not in state:
        return pd.Series(dtype=float)

    if "DGS10" not in df.columns:
        raise KeyError("Expected 'DGS10' column in DataFrame for DGS10 backcast")

    model = state["model"]
    lags = int(state["lags"])

    fedfunds = df.get("FEDFUNDS")
    curve_spread = df.get("T10Y2Y")
    series = df["DGS10"]

    preds: list[float] = []
    indices: list[pd.Timestamp] = []

    for idx in range(lags, len(series)):
        lag_window = series.iloc[idx - lags : idx][::-1]
        features = list(lag_window)

        ff_val = fedfunds.iloc[idx] if fedfunds is not None else np.nan
        spread_val = curve_spread.iloc[idx] if curve_spread is not None else np.nan
        features.extend([ff_val, spread_val])

        if np.any(pd.isna(features)):
            continue

        yhat = float(model.predict([features])[0])
        preds.append(yhat)
        indices.append(series.index[idx])

    if not preds:
        return pd.Series(dtype=float)

    return pd.Series(preds, index=pd.Index(indices, name=series.index.name), name="dgs10_pred")


# ---------- Prophet Model for Ensemble -----------------------------
def _train_prophet_model(df: pd.DataFrame, target_col: str) -> Optional[Prophet]:
    """
    Train Prophet model for time series forecasting.
    Returns trained model or None if Prophet not available.
    """
    if not PROPHET_AVAILABLE:
        return None

    try:
        # Prepare data for Prophet (needs 'ds' and 'y' columns)
        prophet_df = pd.DataFrame({
            'ds': df.index,
            'y': df[target_col].values
        })

        # Train Prophet model
        model = Prophet(
            changepoint_prior_scale=0.05,
            seasonality_mode='multiplicative',
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False
        )

        # Suppress Prophet's verbose output
        import logging
        logging.getLogger('prophet').setLevel(logging.ERROR)

        model.fit(prophet_df)
        return model
    except Exception as e:
        print(f"[WARN] Prophet training failed: {e}")
        return None


def _predict_with_prophet(model: Prophet, periods: int) -> Optional[pd.Series]:
    """Make forecast with Prophet model."""
    if model is None or not PROPHET_AVAILABLE:
        return None

    try:
        future = model.make_future_dataframe(periods=periods, freq='MS')
        forecast = model.predict(future)

        # Return only the forecasted values (not historical)
        return forecast['yhat'].iloc[-periods:]
    except Exception as e:
        print(f"[WARN] Prophet prediction failed: {e}")
        return None

# -----------------------------------------------------------------
def get_xgboost_based_forecast() -> Dict:
    """
    Returns dict with enhanced forecasting:
      {"historical":{dates,rates}, "forecast":{dates,rates,upper,lower}, "metrics":{...}}
    Includes prediction intervals and model performance metrics.
    Cache refreshes every 24 hours.
    """
    # Check cache first
    cached = _get_cached_metadata()
    if cached and "forecast_data" in cached:
        print(f"[INFO] Using cached forecast from {cached.get('timestamp', 'unknown')}")
        return cached["forecast_data"]

    try:
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("FRED_API_KEY not set")
        fred = Fred(api_key=api_key)
        TARGET = "Mortgage_Rate"
        SERIES = {
            TARGET: "MORTGAGE30US",
            "Unemployment":  "UNRATE",
            "HPI":          "USSTHPI",
            "CaseShiller":  "CSUSHPINSA",
            "CPI":          "CPIAUCSL",
            "GDP":          "GDPC1",
            "CreditSpread": "BAA10Y",
            "VIX":          "VIXCLS",
            "Oil":          "DCOILWTICO",
            "FedFunds":     "FEDFUNDS",  # Fed Funds Rate
            "Treasury10Y":  "DGS10",
            "YieldCurveSpread": "T10Y2Y",
            "AvgHourlyEarnings": "CES0500000003",  # Average Hourly Earnings - All Employees
        }

        print("[INFO] Fetching FRED data...")
        df = pd.concat(
            [fred.get_series(s, '2010-01-01').rename(n) for n, s in SERIES.items()],
            axis=1
        ).resample('MS').mean().ffill().dropna()

        # Apply publication lags so we only use information available at prediction time.
        df = prepare_macro_dataframe(df)

        # ---------- Prepare features ----------
        print("[INFO] Creating lag features with rolling statistics...")
        df_lags = _create_lag_features(df, 6)
        X, y    = df_lags.drop(columns=[TARGET]), df_lags[TARGET]

        # ---------- Validate model performance ----------
        print("[INFO] Running walk-forward validation (this may take a minute)...")
        metrics = _validate_model_performance(X, y, n_splits=3)
        print(f"[INFO] Model validation complete: RMSE={metrics['rmse']}, MAE={metrics['mae']}, MAPE={metrics['mape']}%")

        # ---------- Train main XGBoost model ----------
        print("[INFO] Training main forecast model...")
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        model.fit(X, y, verbose=False)

        # ---------- Forecast each macro driver with ARIMA ----------
        horizon = 24
        print(f"[INFO] Forecasting {horizon} months of macro indicators...")
        fut_paths = {col: _forecast_series(df[col], horizon)
                     for col in SERIES if col != TARGET}

        # ---------- Iterative mortgage-rate forecast ---------------
        print("[INFO] Generating iterative rate forecast with confidence bands...")
        df_fut = df.copy()
        preds = []

        for step in range(horizon):
            # stitch in that month's macro forecasts
            next_date = df.index[-1] + pd.DateOffset(months=step+1)
            row = {col: fut_paths[col].loc[next_date] for col in fut_paths}
            df_fut = pd.concat([df_fut,
                                pd.DataFrame(row, index=[next_date])], axis=0)

            X_pred = _create_lag_features(df_fut, 6).drop(columns=[TARGET]).iloc[-1:]

            # Main prediction
            next_r = float(model.predict(X_pred)[0])
            df_fut.loc[next_date, TARGET] = next_r
            preds.append(next_r)

        # ---------- package output ----------
        hist_dates = df.index[-3:]
        hist_rates = df[TARGET].iloc[-3:].round(3).tolist()
        fut_dates  = pd.date_range(df.index[-1]+pd.DateOffset(months=1),
                                   periods=horizon, freq='MS')
        fut_rates  = [round(r,3) for r in preds]

        # duplicate connector point so line is continuous
        fut_dates = [hist_dates[-1]] + list(fut_dates)
        fut_rates = [hist_rates[-1]] + fut_rates

        iso = lambda idx: [d.strftime('%Y-%m-%d') for d in idx]

        result = {
            "historical": {"dates": iso(hist_dates), "rates": hist_rates},
            "forecast": {
                "dates": iso(fut_dates),
                "rates": fut_rates
            },
            "metrics": {
                **metrics,
                "model_trained": datetime.now().isoformat(),
                "data_points": len(df),
                "features": len(X.columns)
            }
        }

        # Cache the result
        _save_cache_metadata({"forecast_data": result})
        print("[INFO] Forecast complete and cached successfully!")

        return result

    except Exception as exc:
        print(f"[ERROR] XGBoost forecast failed → {exc}")
        import traceback
        traceback.print_exc()
        return None


# ───── Helper for personalised forecast ───────────────────────
def calculate_final_rate_forecast(base_rate_forecast: Dict, form: Dict) -> Dict:
    """
    Applies user-specific adjustments to the base-rate forecast.
    Now includes confidence bands if available.
    """
    if not base_rate_forecast:
        return None

    rate_info  = calculate_rate(form.copy())
    adjustment = rate_info["final_rate"] - rate_info["base_rate"]

    all_rates = (
        base_rate_forecast['historical']['rates'] +
        base_rate_forecast['forecast']['rates'][1:]
    )
    all_dates = (
        base_rate_forecast['historical']['dates'] +
        base_rate_forecast['forecast']['dates'][1:]
    )

    final_rates = [round(r + adjustment, 3) for r in all_rates]

    return {'dates': all_dates, 'rates': final_rates}


# ---------- NEW: Ensemble Forecast with Multiple Horizons ----------
def get_ensemble_forecast(horizon_months: int = 24, use_ensemble: bool = True) -> Dict:
    """
    Enhanced forecasting with ensemble methods and flexible horizons.

    Args:
        horizon_months: Forecast period (6, 12, or 24 months)
        use_ensemble: If True, combines XGBoost + LSTM + Prophet

    Returns:
        Dict with forecasts, confidence intervals, and ensemble metrics
    """
    # Check cache first (keyed by horizon)
    cache_key = f"ensemble_{horizon_months}m" if use_ensemble else f"single_{horizon_months}m"
    cached = _get_cached_metadata()
    evaluation_summary = cached.get("evaluation_summary") if cached else None
    if cached and cache_key in cached:
        cached_result = cached[cache_key]
        forecast_block = cached_result.get("forecast", {}) if isinstance(cached_result, dict) else {}
        cached_rates = forecast_block.get("rates") or []
        usable_series = cached_rates[1:] if len(cached_rates) > 1 else cached_rates
        if _series_is_flat(usable_series, tolerance=0.01):
            print(f"[INFO] Cached {cache_key} forecast looks flat; regenerating.")
        else:
            has_explainability = (
                isinstance(cached_result.get("explainability"), dict)
                and "top_features" in cached_result["explainability"]
            )
            if cached_result.get("drivers") or has_explainability:
                if _augment_forecast_payload(cached_result, evaluation_summary=evaluation_summary):
                    cached[cache_key] = cached_result
                    _save_cache_metadata(cached)
                print(f"[INFO] Using cached {cache_key} forecast from {cached.get('timestamp', 'unknown')}")
                return cached_result
            print(f"[INFO] Cached {cache_key} forecast missing explainability; regenerating.")

    try:
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("FRED_API_KEY not set")
        fred = Fred(api_key=api_key)

        TARGET = "Mortgage_Rate"
        SERIES = {
            TARGET: "MORTGAGE30US",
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

        print(f"[INFO] Fetching FRED data for {horizon_months}-month forecast...")
        df = pd.concat(
            [fred.get_series(s, '2010-01-01').rename(n) for n, s in SERIES.items()],
            axis=1
        ).resample('MS').mean().ffill().dropna()

        # Ensure the feature matrix respects publication delays before modelling.
        df = prepare_macro_dataframe(df)

        if "Treasury10Y" in df.columns and "DGS10" not in df.columns:
            df["DGS10"] = df["Treasury10Y"]

        # Prepare features
        print("[INFO] Creating lag features...")
        df_lags = _create_lag_features(df, 6)
        X, y = df_lags.drop(columns=[TARGET]), df_lags[TARGET]
        feature_cols = list(X.columns)
        spread_feature_cols = [col for col in feature_cols if col != "mortgage_spread"]
        X_spread = X[spread_feature_cols].copy()

        # Validate model performance for specific horizon
        print(f"[INFO] Running validation for {horizon_months}-month horizon...")
        metrics = _validate_model_performance(X, y, n_splits=3, horizon=horizon_months)
        print(f"[INFO] Validation: RMSE={metrics['rmse']}, MAE={metrics['mae']}, MAPE={metrics['mape']}%")

        # Train models
        models = {}

        # 1. XGBoost (always trained)
        print("[INFO] Training XGBoost model...")
        xgb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        xgb_model.fit(X, y, verbose=False)
        models['xgboost'] = xgb_model

        print("[INFO] Training XGBoost spread model...")
        xgb_spread_model = train_xgb_spread(
            df_lags,
            spread_feature_cols,
            horizon_months,
        )
        models['xgboost_spread'] = xgb_spread_model

        # 2. LSTM (if ensemble enabled)
        lstm_model = None
        if use_ensemble and LSTM_AVAILABLE:
            print("[INFO] Training LSTM model...")
            lstm_model = _train_lstm_model(X, y, lookback=12)
            if lstm_model:
                models['lstm'] = lstm_model

        # 3. Prophet (if ensemble enabled)
        prophet_model = None
        if use_ensemble and PROPHET_AVAILABLE:
            print("[INFO] Training Prophet model...")
            prophet_model = _train_prophet_model(df, TARGET)
            if prophet_model:
                models['prophet'] = prophet_model

        dgs10_frame = pd.DataFrame({"DGS10": df["DGS10"]})
        if "FEDFUNDS" in df.columns:
            dgs10_frame["FEDFUNDS"] = df["FEDFUNDS"]
        elif "FedFunds" in df.columns:
            dgs10_frame["FEDFUNDS"] = df["FedFunds"]
        if "T10Y2Y" in df.columns:
            dgs10_frame["T10Y2Y"] = df["T10Y2Y"]
        elif "YieldCurveSpread" in df.columns:
            dgs10_frame["T10Y2Y"] = df["YieldCurveSpread"]

        print("[INFO] Fitting DGS10 ridge forecaster...")
        dgs10_state = fit_dgs10(dgs10_frame)
        dgs10_fore = predict_dgs10(dgs10_state, dgs10_frame, horizon_months)

        # Prepare optional meta-ensemble stacker
        meta_model: Optional[MetaEnsembleModel] = None
        meta_feature_cols: List[str] = []
        meta_feature_candidates = [
            "mortgage_spread",
            "yield_curve_inverted",
            "cpi_vol_6m",
            "spread_momentum_3m",
            "housing_heat_yoy",
        ]
        if use_ensemble and lstm_model is not None:
            xgb_in_sample = pd.Series(
                xgb_model.predict(X), index=X.index, name="xgb_pred"
            )
            lstm_in_sample = _predict_lstm_series(lstm_model, X)
            spread_in_sample = pd.Series(
                xgb_spread_model.predict(X_spread),
                index=X_spread.index,
                name="spread_pred",
            )
            dgs10_in_sample = _generate_dgs10_in_sample(dgs10_frame, dgs10_state)

            meta_feature_cols = [col for col in meta_feature_candidates if col in X.columns]
            aux_features = X.loc[:, meta_feature_cols].copy()

            rate_path_components = spread_in_sample.to_frame().join(
                dgs10_in_sample.rename("dgs10_pred"),
                how="inner",
            )
            rate_path_series = rate_path_components["spread_pred"] + rate_path_components["dgs10_pred"]

            rate_path_series = rate_path_series.dropna()
            aux_features = aux_features.dropna()

            common_index = (
                xgb_in_sample.index
                .intersection(lstm_in_sample.index)
                .intersection(aux_features.index)
                .intersection(rate_path_series.index)
                .intersection(y.index)
            )

            if len(common_index) >= 12:
                meta_model = fit_meta_ensemble(
                    xgb_in_sample.loc[common_index],
                    lstm_in_sample.loc[common_index],
                    aux_features.loc[common_index],
                    y.loc[common_index],
                    rate_path_series=rate_path_series.loc[common_index],
                )
                meta_feature_cols = list(aux_features.columns)
            else:
                meta_feature_cols = []

        # Forecast macro indicators
        print(f"[INFO] Forecasting {horizon_months} months of indicators...")
        fut_paths = {col: _forecast_series(df[col], horizon_months)
                     for col in SERIES if col != TARGET}

        # Iterative ensemble forecasting
        print(f"[INFO] Generating {horizon_months}-month ensemble forecast...")
        df_fut = df.copy()
        ensemble_preds = []
        model_contributions = {name: [] for name in models.keys()}
        model_contributions.setdefault("rate_path_spread", [])
        fallback_used: Optional[str] = None

        for step in range(horizon_months):
            next_date = df.index[-1] + pd.DateOffset(months=step+1)
            row = {col: fut_paths[col].loc[next_date] for col in fut_paths}
            row["DGS10"] = dgs10_fore[step]
            row["Treasury10Y"] = dgs10_fore[step]
            df_fut = pd.concat([df_fut, pd.DataFrame(row, index=[next_date])], axis=0)
            df_fut.loc[next_date, "DGS10"] = dgs10_fore[step]
            if "Treasury10Y" in df_fut.columns:
                df_fut.loc[next_date, "Treasury10Y"] = dgs10_fore[step]

            X_pred = _create_lag_features(df_fut, 6).drop(columns=[TARGET]).iloc[-1:]
            X_pred_spread = X_pred[spread_feature_cols]

            # Get predictions from each model
            predictions = []

            # XGBoost prediction
            xgb_pred = float(xgb_model.predict(X_pred)[0])
            predictions.append(xgb_pred)
            model_contributions['xgboost'].append(xgb_pred)

            spread_pred = float(xgb_spread_model.predict(X_pred_spread)[0])
            model_contributions['xgboost_spread'].append(spread_pred)
            df_fut.loc[next_date, "mortgage_spread"] = spread_pred

            rate_path_spread_val = float(dgs10_fore[step] + spread_pred)
            predictions.append(rate_path_spread_val)
            model_contributions['rate_path_spread'].append(rate_path_spread_val)

            # LSTM prediction
            lstm_pred = None
            if lstm_model and len(df_fut) >= 12:
                X_lstm = _create_lag_features(df_fut, 6).drop(columns=[TARGET])
                lstm_pred = _predict_with_lstm(lstm_model, X_lstm)
                if lstm_pred is not None:
                    predictions.append(lstm_pred)
                    model_contributions['lstm'].append(lstm_pred)

            # Prophet doesn't work iteratively well, skip for now

            # Ensemble: meta stacker when available, otherwise mean
            if meta_model and lstm_pred is not None:
                aux_data: Dict[str, float] = {}
                for col in meta_model.feature_order:
                    if col in X_pred.columns:
                        value = X_pred.iloc[0][col]
                        if pd.isna(value) and col in df_fut.columns:
                            value = df_fut.loc[next_date, col]
                        aux_data[col] = float(value)
                    elif col in df_fut.columns:
                        aux_data[col] = float(df_fut.loc[next_date, col])
                    else:
                        aux_data[col] = np.nan
                aux_features_step = pd.DataFrame(aux_data, index=[next_date])
                rate_path_step = pd.Series(
                    [rate_path_spread_val],
                    index=[next_date],
                    name="rate_path_spread",
                )
                blended_series = predict_meta_ensemble(
                    meta_model,
                    pd.Series([xgb_pred], index=[next_date], name="xgb_pred"),
                    pd.Series([lstm_pred], index=[next_date], name="lstm_pred"),
                    aux_features_step,
                    rate_path_series=rate_path_step,
                )
                ensemble_pred = float(blended_series.iloc[0])
            else:
                ensemble_pred = float(np.mean(predictions))
            df_fut.loc[next_date, TARGET] = ensemble_pred
            ensemble_preds.append(ensemble_pred)

        # Package output
        xgb_series = model_contributions.get("xgboost")
        rate_path_series = model_contributions.get("rate_path_spread")
        if _series_is_flat(ensemble_preds, tolerance=0.01):
            fallback_candidates: List[Tuple[str, List[float]]] = []
            if rate_path_series and len(rate_path_series) == len(ensemble_preds):
                fallback_candidates.append(("rate_path_spread", rate_path_series))
            if xgb_series and len(xgb_series) == len(ensemble_preds):
                fallback_candidates.append(("xgboost", xgb_series))

            for label, candidate in fallback_candidates:
                if not _series_is_flat(candidate, tolerance=0.005):
                    ensemble_preds = list(candidate)
                    fallback_used = label
                    print(f"[INFO] Ensemble predictions flat; falling back to {label} path.")
                    break

        hist_dates = df.index[-3:]
        hist_rates = df[TARGET].iloc[-3:].round(3).tolist()
        fut_dates = pd.date_range(df.index[-1]+pd.DateOffset(months=1),
                                  periods=horizon_months, freq='MS')
        fut_rates = [round(r, 3) for r in ensemble_preds]

        # Connector point
        fut_dates = [hist_dates[-1]] + list(fut_dates)
        fut_rates = [hist_rates[-1]] + fut_rates

        iso = lambda idx: [d.strftime('%Y-%m-%d') for d in idx]

        result = {
            "historical": {"dates": iso(hist_dates), "rates": hist_rates},
            "forecast": {
                "dates": iso(fut_dates),
                "rates": fut_rates
            },
            "metrics": {
                **metrics,
                "model_trained": datetime.now().isoformat(),
                "data_points": len(df),
                "features": len(X.columns),
                "ensemble": use_ensemble,
                "models_used": list(models.keys()),
                "horizon_months": horizon_months,
                "fallback_model": fallback_used,
            }
        }

        model_label = "meta_ensemble" if meta_model else (
            "ensemble_mean" if use_ensemble and "lstm" in models else "xgboost"
        )
        if fallback_used:
            model_label = f"{model_label}+{fallback_used}"
        _augment_forecast_payload(
            result,
            model_label=model_label,
            evaluation_summary=evaluation_summary,
        )

        # Cache the result
        if cached is None:
            cached = {}
        cached[cache_key] = result
        if evaluation_summary is not None and "evaluation_summary" not in cached:
            cached["evaluation_summary"] = evaluation_summary
        _save_cache_metadata(cached)
        print(f"[INFO] {cache_key} forecast complete and cached!")

        return result

    except Exception as exc:
        print(f"[ERROR] Ensemble forecast failed → {exc}")
        import traceback
        traceback.print_exc()
        return None


# ───── Sample listings (unchanged) ─────────────────────────────
PROPERTY_DB = {
    "123 Main St, Boston, MA":  {"listing_price":360_000,"property_type":"single_family","location_risk":"medium","state":"MA"},
    "456 Oak Ave, Phoenix, AZ": {"listing_price":525_000,"property_type":"condo",        "location_risk":"low",   "state":"AZ"},
    "789 Pine Rd, Miami, FL":   {"listing_price":275_000,"property_type":"townhouse",    "location_risk":"high",  "state":"FL"},
    "12 Bay View, Seattle, WA": {"listing_price":815_000,"property_type":"single_family","location_risk":"medium","state":"WA"},
    "99 Elk Trl, Bozeman, MT":  {"listing_price":640_000,"property_type":"cabin",        "location_risk":"low",   "state":"MT"},
    "7 Cedar St, Newark, NJ":   {"listing_price":410_000,"property_type":"duplex",       "location_risk":"high",  "state":"NJ"},
    "55 Ocean Dr, Newport, RI": {"listing_price":1_250_000,"property_type":"single_family","location_risk":"high","state":"RI"},
    "3 Tech Park, Austin, TX":  {"listing_price":540_000,"property_type":"condo",        "location_risk":"medium","state":"TX"},
    "321 Vine Ln, Napa, CA":    {"listing_price":980_000,"property_type":"farmhouse",    "location_risk":"low",   "state":"CA"},
    "18 Aspen Ct, Denver, CO":  {"listing_price":495_000,"property_type":"townhouse",    "location_risk":"medium","state":"CO"},
}
