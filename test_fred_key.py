# test_fred_key.py (Updated Version)
import os
from pathlib import Path  # <-- Import the Path object
from dotenv import load_dotenv
from fredapi import Fred

# --- NEW: Explicitly build the path to the .env file ---
# This looks for the .env file in the same directory as this script.
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)
# ---------------------------------------------------------

api_key = os.getenv("FRED_API_KEY")

if not api_key:
    print("---")
    print("TEST FAILED: Could not find FRED_API_KEY in your .env file, even with an explicit path.")
    print("---")
else:
    print(f"Found API Key ending in: ...{api_key[-4:]}")
    try:
        print("Attempting to connect to FRED with this key...")
        fred = Fred(api_key=api_key)
        gdp_series = fred.get_series('GDP') 
        print("---")
        print("TEST SUCCEEDED: Successfully fetched data from FRED.")
        print(f"Latest GDP value found: {gdp_series.iloc[-1]}")
        print("---")
    except Exception as e:
        print("---")
        print("TEST FAILED: The API key appears to be invalid or there was a network issue.")
        print(f"The underlying error from the fredapi library was: {e}")
        print("---")