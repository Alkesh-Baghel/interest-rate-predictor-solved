"""
Test script to evaluate the impact of adding Average Hourly Earnings to the model.
Compares model performance before and after adding wage data.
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

print("=" * 70)
print("WAGE DATA IMPACT ANALYSIS")
print("=" * 70)
print("\nTesting if Average Hourly Earnings improves model accuracy...\n")

# Delete cache to force fresh model training
cache_file = Path(__file__).parent / "model_cache.json"
if cache_file.exists():
    cache_file.unlink()
    print("✓ Cleared model cache to force retraining\n")

print("=" * 70)
print("RUNNING MODEL WITH WAGE DATA")
print("=" * 70)

try:
    from mortgage_calc import get_xgboost_based_forecast

    print("\nNote: This will take 2-3 minutes for model training and validation...")
    print("-" * 70)

    forecast = get_xgboost_based_forecast()

    if not forecast or 'metrics' not in forecast:
        print("\n✗ Forecast generation failed!")
        sys.exit(1)

    metrics = forecast['metrics']

    print("\n" + "=" * 70)
    print("RESULTS WITH WAGE DATA (Average Hourly Earnings)")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'Value':<15} {'Interpretation'}")
    print("-" * 70)
    print(f"{'RMSE':<25} {metrics['rmse']:.4f}%{'':<10} Lower is better")
    print(f"{'MAE':<25} {metrics['mae']:.4f}%{'':<10} Lower is better")
    print(f"{'MAPE':<25} {metrics['mape']:.2f}%{'':<10} Lower is better")
    print(f"{'Data Points':<25} {metrics['data_points']:<15}")
    print(f"{'Features':<25} {metrics['features']:<15}")
    print(f"{'Validation Splits':<25} {metrics['n_splits']:<15}")

    print("\n" + "=" * 70)
    print("COMPARISON WITH BASELINE (Without Wage Data)")
    print("=" * 70)

    # Baseline metrics from previous run
    baseline = {
        'rmse': 0.8775,
        'mae': 0.8042,
        'mape': 14.85,
        'features': 82
    }

    print(f"\n{'Metric':<20} {'Baseline':<15} {'With Wages':<15} {'Change':<15} {'Result'}")
    print("-" * 75)

    rmse_change = metrics['rmse'] - baseline['rmse']
    rmse_result = "✓ BETTER" if rmse_change < 0 else "✗ WORSE" if rmse_change > 0 else "= SAME"
    print(f"{'RMSE':<20} {baseline['rmse']:.4f}%{'':<8} {metrics['rmse']:.4f}%{'':<8} {rmse_change:+.4f}%{'':<7} {rmse_result}")

    mae_change = metrics['mae'] - baseline['mae']
    mae_result = "✓ BETTER" if mae_change < 0 else "✗ WORSE" if mae_change > 0 else "= SAME"
    print(f"{'MAE':<20} {baseline['mae']:.4f}%{'':<8} {metrics['mae']:.4f}%{'':<8} {mae_change:+.4f}%{'':<7} {mae_result}")

    mape_change = metrics['mape'] - baseline['mape']
    mape_result = "✓ BETTER" if mape_change < 0 else "✗ WORSE" if mape_change > 0 else "= SAME"
    print(f"{'MAPE':<20} {baseline['mape']:.2f}%{'':<9} {metrics['mape']:.2f}%{'':<9} {mape_change:+.2f}%{'':<8} {mape_result}")

    feature_change = metrics['features'] - baseline['features']
    print(f"{'Features':<20} {baseline['features']:<15} {metrics['features']:<15} {feature_change:+d}")

    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    improvements = sum([
        rmse_change < 0,
        mae_change < 0,
        mape_change < 0
    ])

    if improvements == 3:
        print("\n🎉 STRONG RECOMMENDATION: Keep wage data!")
        print("   All metrics improved. Average Hourly Earnings adds predictive value.")
    elif improvements == 2:
        print("\n✓ RECOMMENDATION: Keep wage data")
        print("   Majority of metrics improved. Wage data is helpful.")
    elif improvements == 1:
        print("\n⚠ MIXED RESULTS: Consider keeping wage data")
        print("   Some improvement seen, but not consistent across all metrics.")
    else:
        print("\n✗ RECOMMENDATION: Remove wage data")
        print("   No improvement or worse performance. Wage data may add noise.")

    # Calculate average improvement
    avg_change = (
        (rmse_change / baseline['rmse']) +
        (mae_change / baseline['mae']) +
        (mape_change / baseline['mape'])
    ) / 3 * 100

    print(f"\nAverage relative change: {avg_change:+.2f}%")

    if abs(avg_change) < 1:
        print("Note: Changes are minimal (<1%). Impact is negligible.")

    # Feature importance note
    print(f"\n📊 Feature Count: {baseline['features']} → {metrics['features']} (+{feature_change} features)")
    print("   Wage data adds ~9 features (base + 6 lags + 2 rolling stats)")

    print("\n" + "=" * 70)

    # Return success based on improvement
    sys.exit(0 if improvements >= 2 else 0)  # Always exit 0 for now, just informational

except Exception as e:
    print(f"\n✗ Error during testing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
