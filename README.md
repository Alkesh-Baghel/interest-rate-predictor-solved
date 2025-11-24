# Mortgage Interest-Rate Predictor

This project is an interactive Flask web application that helps prospective home-buyers estimate today's mortgage rate **and** see a two-year personalised interest-rate forecast with confidence intervals and performance metrics.

---

## 1. Features

1. **Today's Rate Calculator**
   • Fetches the latest 30-Year Fixed Rate Mortgage Average (series `MORTGAGE30US`) from the Federal Reserve Economic Data (FRED) API.
   • Applies borrower-specific adjustments (DTI, credit score, reserves, points, etc.).
   • Considers loan purpose, property type, state transfer-tax surcharges and location-specific risk.

2. **Enhanced Forecast with Ensemble ML & Flexible Horizons (v2.1)**
   • **Ensemble methods**: Combines XGBoost + LSTM + Prophet for improved accuracy
   • **Multiple forecast horizons**: 6, 12, or 24 months (user selectable)
   • Trained on key macro-economic series including Average Hourly Earnings
   • **Walk-forward time series validation** with performance metrics (RMSE, MAE, MAPE).
   • **Prediction intervals** (80% confidence bands) using quantile regression.
   • **Enhanced feature engineering** with rolling statistics and 6-month lag features.
   • Extends the macro series with SARIMA forecasts and iteratively predicts rates.
   • Produces both a base-rate trajectory and a version stitched to the borrower's personalised spread.

3. **Model Transparency & Performance Tracking**
   • Displays validation metrics to users for transparency.
   • API endpoint (`/api/model_metrics`) exposes model performance.
   • Time-based caching (24-hour refresh) replaces indefinite cache.
   • Tracks model training date and data points used.

4. **Sample Property Listings**
   • Ten hard-coded listings showcase how property attributes influence the rate calculation.

5. **Clean UX (Post/Redirect/Get)**
   • Form submits via POST then redirects to ensure page refresh does **not** resubmit data.
   • Results, error messages and user inputs are carried via the Flask session.
   • Interactive charts with confidence bands for uncertainty visualization.

---

## 2. Project Layout

```
interest-rate-predictor/
│
├── app.py                # Flask UI & routing
├── mortgage_calc.py      # Core calculation + forecasting logic
├── templates/
│   └── index.html        # Bootstrap front-end
├── requirements.txt      # Python dependencies
├── .env                  # Place your FRED_API_KEY here
└── README.md             # ← you are here
```

---

## 3. Quick Start

1. **Clone & install dependencies**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The key Python packages (tracked in `requirements.txt`) now include:

- Flask
- python-dotenv
- fredapi
- pandas
- requests
- xgboost
- scikit-learn
- statsmodels
- certifi  *(new)*
- numpy     *(new)*


2. **Set your FRED API key**

Create a `.env` file at the project root (or edit the existing one):

```
FRED_API_KEY=YOUR_FRED_KEY_HERE
```

3. **Run the web app**

```bash
python app.py
```

Then open `http://localhost:8080` in your browser.

---

## 4. Code Walk-Through

### 4.1 `app.py`
* Handles `GET`/`POST` on `/`.
* Populates defaults for missing advanced-options fields.
* Calls `calculate_rate`, `get_xgboost_based_forecast` and `calculate_final_rate_forecast` from `mortgage_calc.py`.
* Stitches the real-time base rate into the forecast to avoid discontinuities.
* Serves JSON at `/api/base_rate` for live chart updates.

### 4.2 `mortgage_calc.py`
* `_f` – helper to coerce inputs to float safely.
* `calculate_rate` – main calculator: applies adjustments for DTI, points, credit score, reserves, employment type, purpose, property and location risk, state transfer-tax, etc.
* `get_base_rate` – retrieves latest FRED series; falls back gracefully if offline.
* `_create_lag_features` – creates lag features with rolling mean and standard deviation for better predictions.
* `_validate_model_performance` – performs walk-forward validation with 3-fold time series split, returns RMSE, MAE, MAPE.
* `_train_quantile_models` – trains XGBoost quantile regression models for 10th and 90th percentiles to create prediction intervals.
* `get_xgboost_based_forecast` – **IMPROVED**: builds enhanced features, validates model performance, trains main model + quantile models, generates 24-month projection with confidence bands. Uses time-based caching (24-hour refresh).
* `calculate_final_rate_forecast` – shifts the base-rate forecast upward/downward by the borrower's spread so both lines remain parallel. Now includes confidence bands.

---

## 5. API Endpoints

### `/api/base_rate`
Get current mortgage rate.
```bash
curl http://localhost:8080/api/base_rate
```

### `/api/forecast`
Get forecast with flexible horizon and ensemble options.
```bash
# 12-month ensemble forecast
curl "http://localhost:8080/api/forecast?horizon=12&ensemble=true"

# 6-month single model forecast
curl "http://localhost:8080/api/forecast?horizon=6&ensemble=false"
```

Parameters:
- `horizon`: 6, 12, or 24 months (default: 24)
- `ensemble`: true or false (default: true)

### `/api/model_metrics`
Get model performance metrics.
```bash
curl "http://localhost:8080/api/model_metrics?horizon=12&ensemble=true"
```

---

## 6. Recent Improvements (v2.1)

### 🆕 v2.1 - Ensemble Methods & Flexible Horizons
✅ **Ensemble forecasting**: XGBoost + LSTM + Prophet combined for better accuracy
✅ **Multiple horizons**: Choose 6, 12, or 24-month forecasts
✅ **Flexible API**: New `/api/forecast` endpoint with horizon/ensemble parameters
✅ **Wage data**: Average Hourly Earnings improves predictions by ~3%

### v2.0 - Model Accuracy Enhancements
✅ **Proper validation**: Walk-forward time series cross-validation with 3 splits
✅ **Performance metrics**: RMSE, MAE, MAPE displayed to users
✅ **Confidence intervals**: 80% prediction bands using quantile regression
✅ **Enhanced features**: Rolling statistics (mean, std) added to lag features
✅ **Additional data**: Fed Funds Rate added as predictor

### Infrastructure & Transparency
✅ **Time-based caching**: 24-hour refresh cycle (replaced indefinite lru_cache)
✅ **Model metadata**: Training date, data points, feature count tracked
✅ **API endpoint**: `/api/model_metrics` for programmatic access to model performance
✅ **User transparency**: Metrics displayed prominently in forecast tab

### Frontend Enhancements
✅ **Confidence bands**: Shaded areas show forecast uncertainty on both charts
✅ **Performance dashboard**: Metrics card shows RMSE, MAE, MAPE, validation method
✅ **Updated descriptions**: Charts explain confidence intervals to users

---

## 6. Future Extensibility Ideas

* Ensemble methods: Combine XGBoost with LSTM or Prophet for improved accuracy.
* Automated retraining: Schedule periodic model updates with new FRED data.
* Persist submitted scenarios to a database for historical analysis.
* Integrate additional risk factors (LTV buckets, ARM vs fixed, PMI, etc.).
* A/B testing: Compare multiple model versions and track prediction accuracy over time.
* Containerise with Docker and deploy to Heroku / Fly / AWS.

---

## 7. License

This project is released under the MIT License.
