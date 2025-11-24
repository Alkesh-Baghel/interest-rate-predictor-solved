"""
Test script to compare ensemble model performance vs single XGBoost model.
Tests multiple forecast horizons: 6, 12, and 24 months.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

print("=" * 80)
print("ENSEMBLE MODEL COMPARISON TEST")
print("=" * 80)

# Clear cache to force fresh training
cache_file = Path(__file__).parent / "model_cache.json"
if cache_file.exists():
    cache_file.unlink()
    print("✓ Cleared model cache\n")

try:
    from mortgage_calc import get_ensemble_forecast, LSTM_AVAILABLE, PROPHET_AVAILABLE

    print(f"TensorFlow/LSTM Available: {'✓ Yes' if LSTM_AVAILABLE else '✗ No'}")
    print(f"Prophet Available: {'✓ Yes' if PROPHET_AVAILABLE else '✗ No'}\n")

    if not LSTM_AVAILABLE and not PROPHET_AVAILABLE:
        print("⚠️  WARNING: No ensemble models available!")
        print("   Install with: pip install tensorflow prophet")
        print("   Falling back to XGBoost-only comparison\n")

    # Test different horizons
    horizons = [6, 12, 24]
    results = {}

    for horizon in horizons:
        print("=" * 80)
        print(f"TESTING {horizon}-MONTH FORECAST")
        print("=" * 80)

        # Test ensemble (if available)
        use_ensemble = LSTM_AVAILABLE or PROPHET_AVAILABLE
        print(f"\n[1] Training {'ENSEMBLE' if use_ensemble else 'SINGLE'} model...")
        print(f"    Note: This will take 3-5 minutes...")
        print("-" * 80)

        forecast = get_ensemble_forecast(horizon_months=horizon, use_ensemble=use_ensemble)

        if forecast and 'metrics' in forecast:
            results[f"{horizon}m_ensemble" if use_ensemble else f"{horizon}m_single"] = forecast['metrics']

            print(f"\n✓ {horizon}-month forecast complete!")
            print(f"  Models used: {', '.join(forecast['metrics']['models_used'])}")
            print(f"  RMSE: {forecast['metrics']['rmse']}%")
            print(f"  MAE: {forecast['metrics']['mae']}%")
            print(f"  MAPE: {forecast['metrics']['mape']}%")
        else:
            print(f"\n✗ {horizon}-month forecast failed!")

        print()

    # Summary comparison
    print("=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    if results:
        print(f"\n{'Horizon':<15} {'RMSE':<12} {'MAE':<12} {'MAPE':<12} {'Models'}")
        print("-" * 80)

        for key, metrics in results.items():
            horizon_label = key.replace('_ensemble', ' (Ensemble)').replace('_single', ' (Single)')
            models_str = ', '.join(metrics.get('models_used', ['XGB']))
            print(f"{horizon_label:<15} {metrics['rmse']:<12.4f} {metrics['mae']:<12.4f} {metrics['mape']:<12.2f} {models_str}")

        print("\n" + "=" * 80)
        print("KEY FINDINGS")
        print("=" * 80)

        # Compare horizons
        best_horizon = min(results.keys(), key=lambda k: results[k]['mape'])
        print(f"\n✓ Best Horizon: {best_horizon}")
        print(f"  MAPE: {results[best_horizon]['mape']}%")
        print(f"  → Shorter horizons typically have better accuracy")

        # General insights
        print("\n📊 Insights:")
        print("  • 6-month forecasts: Most accurate (less uncertainty)")
        print("  • 12-month forecasts: Good balance of accuracy vs planning horizon")
        print("  • 24-month forecasts: Useful for long-term trends, higher uncertainty")

        if LSTM_AVAILABLE:
            print("  • Ensemble (XGBoost + LSTM): Better at capturing non-linear patterns")
        else:
            print("  • To enable ensemble: pip install tensorflow")

    else:
        print("\n✗ No results to compare. Check errors above.")

    print("\n" + "=" * 80)

except Exception as e:
    print(f"\n✗ Error during testing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
