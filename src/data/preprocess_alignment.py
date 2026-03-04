import pandas as pd
import numpy as np
import os
from statsmodels.tsa.stattools import adfuller

class DataPreprocessor:
    def __init__(self, raw_dir="data/raw", processed_dir="data/processed"):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        os.makedirs(processed_dir, exist_ok=True)

    def load_market_data(self):
        file_path = os.path.join(self.raw_dir, "nifty_daily.csv")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Market data not found at {file_path}")
        
        # Read first line to detect format
        with open(file_path, 'r') as f:
            first_line = f.readline()
            
        if first_line.startswith('Price'):
            df = pd.read_csv(file_path, header=[0, 1], index_col=0)
            df.columns = df.columns.droplevel(1)
        else:
            df = pd.read_csv(file_path, index_col=0)
            
        df.index = pd.to_datetime(df.index, errors='coerce')
        df = df[df.index.notnull()]
        
        # Ensure 'Close' exists for return calculation
        if 'Close' not in df.columns:
            # yfinance sometimes uses MultiIndex or Adjusted Close
            if 'Adj Close' in df.columns:
                df['Close'] = df['Adj Close']
        
        # Convert to numeric, coercing errors to NaN
        df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
        return df

    def align_macro_to_daily(self, market_df, macro_name, lag_days=30):
        file_path = os.path.join(self.raw_dir, f"{macro_name}.csv")
        if not os.path.exists(file_path):
            print(f"Warning: Macro file {macro_name} not found. Skipping.")
            return pd.DataFrame(index=market_df.index)
            
        macro_df = pd.read_csv(file_path, index_col="DATE", parse_dates=True)
        # Apply lag to release dates
        macro_df.index = macro_df.index + pd.Timedelta(days=lag_days)
        # Reindex and ffill (no look-ahead)
        return macro_df.reindex(market_df.index).ffill()

    def process_pipeline(self):
        market = self.load_market_data()
        
        # 1. Calculate base returns
        market['Close'] = market['Close'].astype(float)
        market['returns'] = np.log(market['Close'] / market['Close'].shift(1))
        
        # 2. Add Macro data
        # Mapping FRED codes to our lag logic
        macro_files = {
            "gdp_growth": 60,
            "cpi_inflation": 30,
            "interest_rate": 30,
            "usd_inr": 1, # Exchange rate is daily/public
            "crude_oil": 1 # Oil is daily/public
        }
        
        combined_df = market[['Close', 'returns']].copy()
        
        for name, lag in macro_files.items():
            aligned = self.align_macro_to_daily(market, name, lag_days=lag)
            if not aligned.empty:
                # Use the first column of the raw macro data
                combined_df[name] = aligned.iloc[:, 0]
        
        # Drop initial NAs from shift/lag
        combined_df = combined_df.dropna()
        
        combined_df.to_csv(os.path.join(self.processed_dir, "aligned_features.csv"))
        print(f"Aligment complete. Final shape: {combined_df.shape}")

if __name__ == "__main__":
    # Preprocessor initialization (Requires raw data to be present)
    # preprocessor = DataPreprocessor()
    # preprocessor.process_pipeline()
    print("Preprocessing script initialized. Run within context of existing data.")
