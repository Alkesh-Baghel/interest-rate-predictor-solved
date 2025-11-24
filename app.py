"""
app.py  – Flask API + static asset server for the Mortgage Interest-Rate Calculator
"""
import copy
import os
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

import certifi
import json
import urllib.request
import urllib.parse
from flask_cors import CORS
os.environ["SSL_CERT_FILE"] = certifi.where()
from flask import (
    Flask,
    abort,
    jsonify,
    request,
    send_from_directory,
)
from mortgage_calc import (
    PROPERTY_DB,
    calculate_final_rate_forecast,
    calculate_rate,
    calculate_refinance,
    get_base_rate,
    get_ensemble_forecast,
    state_tax_map,
)

FLAT_FORECAST_TOLERANCE = 0.005  # percentage points

FRED_API_KEY = os.environ.get("FRED_API_KEY")
FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"


def _is_flat_forecast(rates: list[float]) -> bool:
    if not rates or len(rates) < 2:
        return True
    return (max(rates) - min(rates)) < FLAT_FORECAST_TOLERANCE


def _load_ui_forecast(horizon: int) -> tuple[dict | None, str]:
    """Retrieve ensemble forecast, falling back to single-model if path is flat."""
    primary = get_ensemble_forecast(horizon_months=horizon, use_ensemble=True)
    label = "ensemble"
    if primary:
        metrics = primary.get("metrics", {}) if isinstance(primary, dict) else {}
        fallback_model = metrics.get("fallback_model") if isinstance(metrics, dict) else None
        if fallback_model == "xgboost":
            label = "xgb_single"
        elif fallback_model:
            label = fallback_model

        rates = primary.get("forecast", {}).get("rates", [])
        rates_numeric = [float(r) for r in rates]
        if label != "rate_path_spread" and _is_flat_forecast(rates_numeric):
            fallback = get_ensemble_forecast(horizon_months=horizon, use_ensemble=False)
            if fallback:
                primary = fallback
                label = "xgb_single"
    return primary, label


# ── Flask setup ──────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_BUILD_ROOT = BASE_DIR / "frontend" / "dist"
FRONTEND_BUILD_DIRS = [
    FRONTEND_BUILD_ROOT / "spa",
    FRONTEND_BUILD_ROOT,
]
PLACEHOLDER_TEMPLATE = BASE_DIR / "templates" / "index.html"

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")

SERVE_FRONTEND = os.environ.get("SERVE_FRONTEND", "false").lower() in {"true", "1", "yes", "on"}


CORS(app, supports_credentials=True, resources={r"/api/*": {
    "origins": [
        "http://localhost:8080"
    ],
    "methods": ["GET", "POST", "OPTIONS"],  # Allow methods
    "allow_headers": ["Content-Type", "Authorization"]  # Allow headers
}})

# ── neutral mid-point defaults for advanced options ─────────────
ADV_DEFAULTS = {
    "dti_ratio":          "0.36",
    "reserves_months":    "2",
    "loan_purpose":       "purchase",
    "buydown_points":     "0",
    "employment_type":    "w2",
    "loan_type":          "conventional",
    "debt_credit_cards":  "0",
    "debt_auto_loans":    "0",
    "debt_student_loans": "0",
}


def _prepare_form_payload(payload: dict, mode: str) -> tuple[dict, bool]:
    """Normalize incoming payload, apply defaults, and tag the request mode."""
    form_vals = {k: ("" if v is None else str(v)) for k, v in payload.items()}
    form_vals["mode"] = mode

    defaults_applied = False
    if mode == "calculator":
        for key, default in ADV_DEFAULTS.items():
            if not form_vals.get(key, "").strip():
                form_vals[key] = default
                defaults_applied = True

    return form_vals, defaults_applied


def _normalize_horizon(raw_horizon) -> int:
    try:
        horizon = int(raw_horizon)
    except (TypeError, ValueError):
        horizon = 12
    if horizon not in (6, 12, 24):
        horizon = 12
    return horizon


def _build_forecast_payload(form_vals: dict, true_final_rate, horizon: int) -> dict:
    base_forecast_raw, forecast_label = _load_ui_forecast(horizon)
    base_rate, last_update = get_base_rate()

    if base_forecast_raw:
        stitched = copy.deepcopy(base_forecast_raw)
        stitched["historical"]["rates"][-1] = base_rate
        stitched["forecast"]["rates"][0] = base_rate
    else:
        stitched = None

    final_rate_forecast = None
    if base_forecast_raw:
        final_rate_forecast = calculate_final_rate_forecast(copy.deepcopy(base_forecast_raw), form_vals)
        if final_rate_forecast and true_final_rate is not None:
            try:
                stitch_index = len(base_forecast_raw["historical"]["rates"]) - 1
                final_rate_forecast["rates"][stitch_index] = round(float(true_final_rate), 3)
            except (KeyError, TypeError, ValueError):
                pass

    base_rate_metrics = (
        dict(base_forecast_raw.get("metrics", {})) if base_forecast_raw else {}
    )

    return {
        "base_rate": base_rate,
        "last_update": last_update,
        "base_rate_forecast": stitched,
        "base_rate_metrics": base_rate_metrics,
        "final_rate_forecast": final_rate_forecast,
        "forecast_label": forecast_label,
        "horizon": horizon,
    }


def _fred_latest(series_id: str) -> Optional[float]:
    """Fetch latest observation value for a FRED series.

    Returns None if the API key is missing or if the request fails.
    """

    if not FRED_API_KEY:
        return None

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "sort_order": "desc",
        "limit": 1,
    }
    url = f"{FRED_BASE_URL}?{urllib.parse.urlencode(params)}"

    try:
        with urllib.request.urlopen(url, timeout=5) as resp:  # nosec B310
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
    except Exception:
        return None

    obs = (data or {}).get("observations") or []
    if not obs:
        return None
    try:
        return float(obs[0]["value"])
    except (KeyError, TypeError, ValueError):
        return None


def _compute_apr(rate_pct: Optional[float], points_pct: Optional[float], term_years: int) -> Optional[float]:
    """Simple APR approximation: rate + points/term_years.

    Both inputs are in percentage points (e.g. 6.25, 1.99).
    """

    if rate_pct is None:
        return None
    if not points_pct or term_years <= 0:
        return rate_pct
    try:
        return rate_pct + (points_pct / float(term_years))
    except Exception:
        return rate_pct


def _resolve_frontend_dir() -> Path | None:
    for candidate in FRONTEND_BUILD_DIRS:
        if candidate.is_dir() and (candidate / "index.html").is_file():
            return candidate
    return None


if SERVE_FRONTEND:
    @app.get("/", defaults={"path": ""})
    @app.get("/<path:path>")
    def serve_frontend(path: str):
        """Serve the compiled React frontend, falling back to a placeholder."""
        if path.startswith("api/"):
            abort(404)

        build_dir = _resolve_frontend_dir()
        if build_dir:
            asset_path = build_dir / path
            if path and asset_path.is_file():
                return send_from_directory(build_dir, path)

            return send_from_directory(build_dir, "index.html")

        if PLACEHOLDER_TEMPLATE.is_file():
            return send_from_directory(PLACEHOLDER_TEMPLATE.parent, PLACEHOLDER_TEMPLATE.name)

        abort(404)


@app.post("/api/calculate")
def api_calculate():
    payload = request.get_json(silent=True) or {}
    horizon = _normalize_horizon(
        payload.get("forecast_horizon") or payload.get("horizon")
    )

    form_vals, defaults_applied = _prepare_form_payload(payload, mode="calculator")

    try:
        calc_result = calculate_rate(form_vals.copy())
        forecast_payload = _build_forecast_payload(
            form_vals,
            calc_result.get("final_rate") if calc_result else None,
            horizon,
        )
    except Exception as exc:  # pragma: no cover - surfaces backend errors to client
        return jsonify({"error": str(exc)}), 400

    response = {
        "form": form_vals,
        "calculation": calc_result,
        "defaults_applied": defaults_applied,
        **forecast_payload,
    }
    return jsonify(response)


@app.post("/api/refinance")
def api_refinance():
    payload = request.get_json(silent=True) or {}
    horizon = _normalize_horizon(
        payload.get("forecast_horizon") or payload.get("horizon")
    )

    form_vals, _ = _prepare_form_payload(payload, mode="refinance")

    try:
        refi_result = calculate_refinance(form_vals.copy())
        true_final_rate = None
        if refi_result:
            true_final_rate = (
                refi_result.get("refinance", {}).get("rate")
            )
        forecast_payload = _build_forecast_payload(
            form_vals,
            true_final_rate,
            horizon,
        )
    except Exception as exc:  # pragma: no cover - surfaces backend errors to client
        return jsonify({"error": str(exc)}), 400

    response = {
        "form": form_vals,
        "refinance": refi_result,
        **forecast_payload,
    }
    return jsonify(response)


@app.get("/api/options")
def api_options():
    """Expose reference data needed by the frontend UI."""
    properties = [{"address": address, **details} for address, details in PROPERTY_DB.items()]
    states = sorted(state_tax_map.keys())
    return jsonify({"properties": properties, "states": states})


@app.route("/api/base_rate")
def api_base_rate():
    base, updated = get_base_rate()
    return jsonify({"base_rate": base, "last_update": updated})


@app.route("/api/mortgage_products")
def api_mortgage_products():
    """Return dynamic mortgage product tiles using FRED series.

    Products:
    - 30-Year Fixed (rate + points from FRED)
    - 30-Year FHA (rate only from FRED, points approximated from 30Y fixed)
    - 30-Year VA (rate only from FRED, points approximated from 30Y fixed)
    - 5/1 ARM (rate from FRED, points approximated from 30Y fixed)
    - 15-Year Fixed (rate + points from FRED)
    """

    if not FRED_API_KEY:
        return jsonify({"error": "FRED_API_KEY is not configured"}), 500

    # Base conventional series
    rate_30 = _fred_latest("MORTGAGE30US")
    pts_30 = _fred_latest("MORTPTS30US")
    rate_15 = _fred_latest("MORTGAGE15US")
    pts_15 = _fred_latest("MORTPTS15US")

    # FHA / VA 30-year
    rate_fha30 = _fred_latest("OBMMIFHA30YF")
    rate_va30 = _fred_latest("OBMMIVA30YF")

    # 5/1 ARM (Freddie Mac, may be discontinued for latest dates)
    rate_arm5 = _fred_latest("MORTGAGE5US")

    products: list[dict[str, Any]] = []

    # 30-Year Fixed
    apr_30 = _compute_apr(rate_30, pts_30, term_years=30)
    products.append(
        {
            "id": "30_fixed",
            "title": "30-Year Fixed",
            "tag": "Most popular",
            "rate": rate_30,
            "apr": apr_30,
            "points": pts_30,
            "term_years": 30,
            "features": [
                "3% min down payment",
                "Lower payments due to longer term",
            ],
        }
    )

    # 30-Year FHA (approximate points from conventional 30Y)
    apr_fha30 = _compute_apr(rate_fha30, pts_30, term_years=30)
    products.append(
        {
            "id": "30_fha",
            "title": "30-Year FHA",
            "tag": "Lower credit profiles",
            "rate": rate_fha30,
            "apr": apr_fha30,
            "points": pts_30,
            "term_years": 30,
            "features": [
                "3.5% min down payment",
                "Looser credit/debt requirements",
            ],
        }
    )

    # 30-Year VA (approximate points from conventional 30Y)
    apr_va30 = _compute_apr(rate_va30, pts_30, term_years=30)
    products.append(
        {
            "id": "30_va",
            "title": "30-Year VA",
            "tag": "Eligible military",
            "rate": rate_va30,
            "apr": apr_va30,
            "points": pts_30,
            "term_years": 30,
            "features": [
                "0% down payment",
                "No private mortgage insurance",
            ],
        }
    )

    # 5/1 ARM – use ARM rate + 30Y points for APR approximation
    apr_arm5 = _compute_apr(rate_arm5, pts_30, term_years=30)
    products.append(
        {
            "id": "5_1_arm",
            "title": "5/1 ARM",
            "tag": "Lower initial rate",
            "rate": rate_arm5,
            "apr": apr_arm5,
            "points": pts_30,
            "term_years": 30,
            "features": [
                "Fixed for 5 years, then adjusts",
                "Good if you plan to move or refinance",
            ],
        }
    )

    # 15-Year Fixed
    apr_15 = _compute_apr(rate_15, pts_15, term_years=15)
    products.append(
        {
            "id": "15_fixed",
            "title": "15-Year Fixed",
            "tag": "Faster payoff",
            "rate": rate_15,
            "apr": apr_15,
            "points": pts_15,
            "term_years": 15,
            "features": [
                "5% min down payment",
                "Pay less interest due to shorter term",
            ],
        }
    )

    # Format numbers nicely for the frontend (percentage values)
    for p in products:
        for key in ("rate", "apr", "points"):
            val = p.get(key)
            p[key] = round(float(val), 3) if isinstance(val, (int, float)) and val is not None else None

    return jsonify({"products": products})

@app.route("/api/model_metrics")
def api_model_metrics():
    """Endpoint to retrieve model performance metrics."""
    horizon = request.args.get('horizon', '24', type=int)
    use_ensemble = request.args.get('ensemble', 'true').lower() == 'true'

    forecast = get_ensemble_forecast(horizon_months=horizon, use_ensemble=use_ensemble)
    if forecast and "metrics" in forecast:
        return jsonify(forecast["metrics"])
    return jsonify({"error": "Metrics not available"}), 404

@app.route("/api/forecast")
def api_forecast():
    """Endpoint to get forecast with flexible horizon and ensemble options."""
    horizon = request.args.get('horizon', '24', type=int)
    use_ensemble = request.args.get('ensemble', 'true').lower() == 'true'

    # Validate horizon
    if horizon not in [6, 12, 24]:
        return jsonify({"error": "Horizon must be 6, 12, or 24 months"}), 400

    forecast = get_ensemble_forecast(horizon_months=horizon, use_ensemble=use_ensemble)
    if forecast:
        return jsonify(forecast)
    return jsonify({"error": "Forecast generation failed"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)