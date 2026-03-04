# AI-Based Risk Prediction in Emerging Financial Markets

This project implements a technically rigorous research framework for predicting financial risk and Value-at-Risk (VaR) in emerging markets (NIFTY 50), using a hybrid LSTM-XGBoost architecture enriched with macroeconomic indicators.

## Project Structure

```text
IITG/
├── data/
│   ├── raw/             # Fetched NIFTY and Macro data
│   └── processed/       # Aligned features and training sets
├── src/
│   ├── data/            # Data acquisition and preprocessing
│   ├── features/        # Feature engineering pipeline
│   ├── models/          # Hybrid model and baseline implementations
│   ├── visualization.py # Result plotting and analysis
│   └── utils.py         # Helper functions
├── outputs/
│   ├── plots/           # Generated performance charts
│   └── models/          # Saved model weights
├── main.py              # Pipeline orchestrator
└── requirements.txt     # Dependency list
```

## Setup & Execution

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Full Pipeline**:
   The `main.py` script executes the entire lifecycle:
   - Data Fetching (Market + Macro)
   - Preprocessing & Point-in-Time Alignment
   - Feature Engineering (30+ indicators)
   - Model Training & Evaluation
   ```bash
   python main.py
   ```

## Key Methodologies

- **Hybrid Modeling**: Uses an LSTM encoder to extract temporal embeddings from high-frequency market data, which are then fused with low-frequency macroeconomic structural indicators in an XGBoost integrator.
- **Leakage Control**: Implements Point-in-Time alignment, ensuring macro variables are only visible to the model after their actual public release date.
- **Statistical Rigor**: Validates VaR coverage using the **Kupiec Likelihood Ratio (POF) test**.
- **Baselines**: Includes GARCH(1,1), Logistic Regression, and Vanilla LSTM benchmarks.

## Academic Context

This project serves as a bridge between high-frequency econometrics and machine learning, addressing the developed-market bias in contemporary research by focusing on the unique volatility regimes of India's NIFTY 50.
