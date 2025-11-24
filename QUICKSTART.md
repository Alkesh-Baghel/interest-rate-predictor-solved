# Quick Start Guide - Interest Rate Predictor v2.0

## Prerequisites
- Python 3.8+ installed
- FRED API key (get free at https://fred.stlouisfed.org/docs/api/api_key.html)

---

## Step 1: Setup Environment

```bash
# Navigate to project directory
cd Interest-rate-predictor

# Create virtual environment (if not exists)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Step 2: Configure API Key

Create a `.env` file in the project root:

```env
FRED_API_KEY=your_fred_api_key_here
FLASK_SECRET_KEY=your-secret-key-change-in-production
```

---

## Step 3: Test the Improvements

```bash
# Run the comprehensive test suite
python test_improvements.py
```

Expected output:
```
✓ All imports successful
✓ FRED API working
✓ Model functions working
✓ Cache system working
✓ Forecast generation working

Total: 5/5 tests passed 🎉
```

---

## Step 4: Run the Application

```bash
# Start the Flask server
python app.py
```

The app will be available at: **http://localhost:8080**

---

## Step 5: Explore the Features

### Calculator Tab
1. Select a property listing or enter custom values
2. Fill in credit score, income stability, and other fields
3. Click "Calculate Rate & See Forecast"
4. View your personalized rate with 2-year forecast
5. **NEW**: See confidence bands (shaded area) showing forecast uncertainty

### Market Forecast Tab
1. Click "View Market Forecast" tab
2. **NEW**: Check the "Model Performance Metrics" card at the top:
   - RMSE, MAE, MAPE metrics
   - Training date and data freshness
   - Validation method used
3. View the 2-year base rate forecast
4. **NEW**: Confidence bands show 80% prediction interval

---

## API Endpoints

### Get Current Base Rate
```bash
curl http://localhost:8080/api/base_rate
```

Response:
```json
{
  "base_rate": 6.27,
  "last_update": "2025-10-16"
}
```

### Get Model Performance Metrics (NEW)
```bash
curl http://localhost:8080/api/model_metrics
```

Response:
```json
{
  "rmse": 0.8775,
  "mae": 0.8042,
  "mape": 14.85,
  "n_splits": 3,
  "model_trained": "2025-10-17T...",
  "data_points": 190,
  "features": 82
}
```

---

## Understanding the Improvements

### Confidence Bands
- **Shaded areas** on charts represent 80% confidence intervals
- **Wider bands** = higher uncertainty
- **Narrower bands** = more confident prediction

### Model Metrics
- **RMSE**: Root Mean Squared Error - average prediction error (lower is better)
- **MAE**: Mean Absolute Error - typical error size (lower is better)
- **MAPE**: Mean Absolute Percentage Error - % error (lower is better)

### Cache Behavior
- Forecasts are cached for **24 hours**
- First request after cache expires will take 2-3 minutes (model training)
- Subsequent requests use cached results (instant)
- Cache file: `model_cache.json`

---

## Troubleshooting

### Issue: "FRED_API_KEY not set"
**Solution**: Ensure `.env` file exists with valid API key

### Issue: Test suite fails on imports
**Solution**: Activate virtual environment and run `pip install -r requirements.txt`

### Issue: Forecast takes too long
**Solution**: This is normal on first run (2-3 min). Subsequent runs use cache.

### Issue: Unicode errors on Windows
**Solution**: The test script automatically handles this. If issues persist, set:
```bash
set PYTHONIOENCODING=utf-8
```

### Issue: Cache not refreshing
**Solution**: Delete `model_cache.json` to force refresh:
```bash
rm model_cache.json  # Linux/Mac
del model_cache.json  # Windows
```

---

## Deployment Notes

### Railway / Heroku / Docker
1. Ensure `FRED_API_KEY` is set in environment variables
2. Set `PORT` environment variable if required by platform
3. Use `gunicorn` for production (already in requirements.txt):
   ```bash
   gunicorn -w 4 -b 0.0.0.0:8080 app:app
   ```

### Security Recommendations
- Change `FLASK_SECRET_KEY` in production
- Use HTTPS in production
- Rate-limit API endpoints if publicly accessible
- Monitor `/api/model_metrics` for model degradation

---

## Performance Monitoring

### Check Model Health
```bash
# Quick metrics check
python -c "from mortgage_calc import get_xgboost_based_forecast; print(get_xgboost_based_forecast()['metrics'])"
```

### Monitor Forecast Accuracy
- Track RMSE/MAE/MAPE over time
- If MAPE > 20%, consider model retraining
- Compare forecasts against actual rates quarterly

---

## Getting Help

### Documentation
- `README.md` - Full project documentation
- `IMPROVEMENTS_SUMMARY.md` - Detailed improvements breakdown
- Code comments in `mortgage_calc.py` and `app.py`

### Testing
- Run `python test_improvements.py` to verify everything works
- Check console output for detailed error messages

---

## What's New in v2.0

✅ Walk-forward validation with RMSE/MAE/MAPE metrics
✅ 80% confidence intervals on all forecasts
✅ Enhanced features: rolling stats + Fed Funds Rate
✅ Smart 24-hour caching system
✅ Model metrics dashboard in UI
✅ `/api/model_metrics` endpoint
✅ Comprehensive test suite
✅ Full transparency on model performance

---

*Happy Forecasting! 🏠📈*
