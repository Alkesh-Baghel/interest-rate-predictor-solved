"""
Test script to verify model improvements are working correctly.
Run this to ensure all enhancements are functional.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Fix Windows console encoding issues
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

def test_imports():
    """Test that all required packages are available."""
    print("\n=== Testing Imports ===")
    try:
        import numpy as np
        import pandas as pd
        import xgboost as xgb
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from fredapi import Fred
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_fred_api():
    """Test FRED API connectivity."""
    print("\n=== Testing FRED API ===")
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        print("✗ FRED_API_KEY not set in .env file")
        return False

    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)
        test_series = fred.get_series_latest_release("MORTGAGE30US")
        if len(test_series) > 0:
            print(f"✓ FRED API working - Latest mortgage rate: {test_series.iloc[-1]}%")
            return True
        else:
            print("✗ FRED API returned empty data")
            return False
    except Exception as e:
        print(f"✗ FRED API error: {e}")
        return False


def test_model_functions():
    """Test core model functions."""
    print("\n=== Testing Model Functions ===")
    try:
        from mortgage_calc import (
            get_base_rate,
            calculate_rate,
            _create_lag_features,
            _validate_model_performance,
            _train_quantile_models
        )

        # Test base rate fetch
        base, updated = get_base_rate()
        print(f"✓ get_base_rate() working - Base rate: {base}% (as of {updated})")

        # Test rate calculation
        test_form = {
            'property_value': 400000,
            'downpayment': 80000,
            'credit_score': 750,
            'income_stability_years': 3,
            'loan_term_years': 30,
            'dti_ratio': 0.35,
            'loan_type': 'conventional',
            'employment_type': 'w2',
            'property_type': 'primary_res',
            'loan_purpose': 'purchase',
            'location_risk': 'medium',
            'state': 'CA'
        }
        result = calculate_rate(test_form)
        print(f"✓ calculate_rate() working - Final rate: {result['final_rate']}%")

        return True
    except Exception as e:
        print(f"✗ Model function error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forecast_generation():
    """Test forecast generation with all improvements."""
    print("\n=== Testing Enhanced Forecast Generation ===")
    print("Note: This may take 2-3 minutes due to model training and validation...")

    try:
        from mortgage_calc import get_xgboost_based_forecast

        forecast = get_xgboost_based_forecast()

        if not forecast:
            print("✗ Forecast generation returned None")
            return False

        # Check structure
        if 'historical' in forecast and 'forecast' in forecast and 'metrics' in forecast:
            print("✓ Forecast structure correct")
        else:
            print("✗ Missing forecast components")
            return False

        # Check metrics
        metrics = forecast['metrics']
        if all(k in metrics for k in ['rmse', 'mae', 'mape', 'model_trained', 'data_points']):
            print(f"✓ Metrics present:")
            print(f"  - RMSE: {metrics['rmse']}%")
            print(f"  - MAE: {metrics['mae']}%")
            print(f"  - MAPE: {metrics['mape']}%")
            print(f"  - Data points: {metrics['data_points']}")
            print(f"  - Features: {metrics['features']}")
        else:
            print("✗ Missing metric fields")
            return False

        # Check confidence intervals
        if 'lower_bound' in forecast['forecast'] and 'upper_bound' in forecast['forecast']:
            print("✓ Confidence intervals present")
            print(f"  - Forecast points: {len(forecast['forecast']['rates'])}")
            print(f"  - Lower bound points: {len(forecast['forecast']['lower_bound'])}")
            print(f"  - Upper bound points: {len(forecast['forecast']['upper_bound'])}")
        else:
            print("✗ Missing confidence intervals")
            return False

        return True

    except Exception as e:
        print(f"✗ Forecast generation error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cache_system():
    """Test the caching mechanism."""
    print("\n=== Testing Cache System ===")
    try:
        from mortgage_calc import _get_cached_metadata, _save_cache_metadata, MODEL_CACHE_FILE

        # Test save
        test_data = {"test": "data", "value": 123}
        _save_cache_metadata(test_data)

        if MODEL_CACHE_FILE.exists():
            print(f"✓ Cache file created at {MODEL_CACHE_FILE}")
        else:
            print("✗ Cache file not created")
            return False

        # Test load
        cached = _get_cached_metadata()
        if cached and cached.get('test') == 'data':
            print("✓ Cache read/write working")
            return True
        else:
            print("✗ Cache data mismatch")
            return False

    except Exception as e:
        print(f"✗ Cache system error: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("INTEREST RATE PREDICTOR - IMPROVEMENTS TEST SUITE")
    print("=" * 60)

    results = []

    results.append(("Imports", test_imports()))
    results.append(("FRED API", test_fred_api()))
    results.append(("Model Functions", test_model_functions()))
    results.append(("Cache System", test_cache_system()))
    results.append(("Forecast Generation", test_forecast_generation()))

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<40} {status}")

    total_passed = sum(1 for _, p in results if p)
    total_tests = len(results)

    print(f"\nTotal: {total_passed}/{total_tests} tests passed")

    if total_passed == total_tests:
        print("\n🎉 All improvements are working correctly!")
        return 0
    else:
        print(f"\n⚠️  {total_tests - total_passed} test(s) failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    exit(main())
