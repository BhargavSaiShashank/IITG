import numpy as np
import pandas as pd

def create_sequences(data, target, window_size=30):
    """
    Converts time-series data into 3D sequences for LSTM training.
    Shape: (Samples, WindowSize, Features)
    """
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:(i + window_size)])
        y.append(target[i + window_size])
    return np.array(X), np.array(y)

def calculate_kupiec_p_value(violations, n, p=0.05):
    """
    Helper for Kupiec Likelihood Ratio test.
    Returns the p-value for the Proportion of Failures.
    """
    from scipy.stats import chi2
    x = violations
    if x == 0: return 1.0
    
    # Likelihood Ratio
    term1 = ((1 - p)**(n - x)) * (p**x)
    term2 = ((1 - (x/n))**(n - x)) * ((x/n)**x)
    
    lr = -2 * np.log(term1 / term2)
    p_val = 1 - chi2.cdf(lr, df=1)
    return p_val

def logger(message, level="INFO"):
    print(f"[{level}] {pd.Timestamp.now()}: {message}")
