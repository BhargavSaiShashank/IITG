import yfinance as yf
import pandas as pd
import os
import argparse

def fetch_market_data(symbol="^NSEI", start="2008-01-01", end="2024-12-31", output_dir="data/raw"):
    """
    Fetches daily market data for a given symbol from Yahoo Finance and saves it to a CSV.
    """
    print(f"Fetching daily data for {symbol} from {start} to {end}...")
    
    try:
        data = yf.download(symbol, start=start, end=end)
        
        if data.empty:
            print(f"No data found for {symbol}.")
            return
            
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = os.path.join(output_dir, "nifty_daily.csv")
        data.to_csv(output_file)
        
        print(f"Successfully saved {symbol} data to {output_file}")
        print(f"Data shape: {data.shape}")
        
    except Exception as e:
        print(f"Error fetching data: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NIFTY 50 market data.")
    parser.add_argument("--start", type=str, default="2008-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-12-31", help="End date (YYYY-MM-DD)")
    
    args = parser.parse_args()
    fetch_market_data(start=args.start, end=args.end)
