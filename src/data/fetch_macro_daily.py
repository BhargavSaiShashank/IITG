import pandas as pd
import pandas_datareader.data as web
import os
import argparse
from datetime import datetime

def fetch_macro_data(start="2008-01-01", end="2024-12-31", output_dir="data/raw"):
    """
    Fetches macroeconomic indicators from FRED and saves to CSV.
    Note: Requires an internet connection.
    """
    # Key Macro Indicators for Emerging Markets (India - Proxy via FRED when available or US Benchmarks)
    # 1. CPI: CPIAUCSPL (US - Benchmarking) or specialized India indices
    # 2. GDP: GDP (US) or equivalent
    # 3. Interest Rates: FEDFUNDS (Global proxy)
    # 4. Exchange Rate: DEXINUS (USD/INR) - Daily
    # 5. Oil: DCOILWTICO (WTI) or DCOILBRENTEU (Brent) - Daily
    
    indicators = {
        'GDP_Growth': 'GDP',             # Quarterly
        'CPI_Inflation': 'CPIAUCSL',     # Monthly
        'Interest_Rate': 'FEDFUNDS',      # Monthly
        'Unemployment': 'UNRATE',         # Monthly
        'USD_INR': 'DEXINUS',             # Daily
        'Crude_Oil': 'DCOILWTICO'        # Daily
    }
    
    print(f"Fetching macro data for {len(indicators)} indicators from {start} to {end}...")
    
    os.makedirs(output_dir, exist_ok=True)
    all_macro = {}
    
    for name, code in indicators.items():
        try:
            print(f"Fetching {name} ({code})...")
            df = web.DataReader(code, 'fred', start, end)
            all_macro[name] = df
            print(f"  Successfully fetched {name}")
        except Exception as e:
            print(f"  Error fetching {name}: {e}")
            
    # Save separately to preserve original frequency and date types
    for name, df in all_macro.items():
        df.to_csv(os.path.join(output_dir, f"{name.lower()}.csv"))
        
    print(f"All available macro data saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch Macroeconomic Indicators from FRED.")
    parser.add_argument("--start", type=str, default="2008-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-12-31", help="End date (YYYY-MM-DD)")
    
    args = parser.parse_args()
    fetch_macro_data(start=args.start, end=args.end)
