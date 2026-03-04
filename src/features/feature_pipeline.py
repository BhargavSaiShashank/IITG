import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

class FeatureEngineer:
    def __init__(self, input_file="data/processed/aligned_features.csv", output_dir="data/processed"):
        self.input_file = input_file
        self.output_dir = output_dir

    def calculate_technical_indicators(self, df):
        """Generates market-specific technical indicators."""
        # Assume 'Close' is in the NIFTY daily data
        data = df.copy()
        
        # 1. Returns and Lags
        data['returns'] = np.log(data['Close'] / data['Close'].shift(1))
        for i in range(1, 11):
            data[f'lag_ret_{i}'] = data['returns'].shift(i)
            
        # 2. Volatility
        data['vol_10d'] = data['returns'].rolling(window=10).std()
        data['vol_30d'] = data['returns'].rolling(window=30).std()
        
        # 3. Moving Averages
        data['ma_20'] = data['Close'].rolling(window=20).mean()
        data['ma_50'] = data['Close'].rolling(window=50).mean()
        data['ma_ratio'] = data['ma_20'] / data['ma_50']
        
        # 4. Momentum (RSI)
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['rsi_14'] = 100 - (100 / (1 + rs))
        
        return data

    def calculate_macro_deltas(self, df):
        """Calculates changes and growth rates in macro variables."""
        data = df.copy()
        
        # Interest Rate Delta
        if 'Interest_Rate' in data.columns:
            data['d_interest_rate'] = data['Interest_Rate'].diff()
            
        # Inflation YoY (already handled by FRED monthly index usually, but let's be explicit)
        if 'CPI_Inflation' in data.columns:
            data['inf_yoy'] = data['CPI_Inflation'].pct_change(periods=252) # Proxy for 1 year daily
            
        # External Shocks: Oil returns and ExRate returns
        if 'Crude_Oil' in data.columns:
            data['oil_ret'] = np.log(data['Crude_Oil'] / data['Crude_Oil'].shift(1))
            
        if 'USD_INR' in data.columns:
            data['ex_ret'] = np.log(data['USD_INR'] / data['USD_INR'].shift(1))
            
        return data

    def filter_features(self, df, max_features=40):
        """Applies correlation filtering to reduce the feature space."""
        # Conceptual: Drop features with corr > 0.80 (strict multicollinearity reduction)
        corr_matrix = df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > 0.80)]
        
        df_filtered = df.drop(columns=to_drop)
        print(f"Dropped {len(to_drop)} redundant features based on >0.80 correlation.")
        return df_filtered

    def run_pipeline(self):
        # 1. Load aligned data
        df = pd.read_csv(self.input_file, index_col=0, parse_dates=True)
        
        # 2. Engineering
        df = self.calculate_technical_indicators(df)
        df = self.calculate_macro_deltas(df)
        
        # 3. Clean and Filter
        df = df.dropna()
        df = self.filter_features(df)
        
        # 4. Save final feature matrix
        df.to_csv(os.path.join(self.output_dir, "final_features.csv"))
        print(f"Feature engineering pipeline complete. Shape: {df.shape}")

if __name__ == "__main__":
    # engineer = FeatureEngineer()
    # engineer.run_pipeline()
    print("Feature engineering pipeline initialized.")
