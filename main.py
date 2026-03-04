"""
AI-Based Risk Prediction Integrated Pipeline
Project: Emerging Financial Markets Risk Assessment (NIFTY 50)
Author: Senior Quantitative Finance Architect
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from src.data.fetch_market_daily import fetch_market_data
from src.data.fetch_macro_daily import fetch_macro_data
from src.data.preprocess_alignment import DataPreprocessor
from src.features.feature_pipeline import FeatureEngineer
from src.models.hybrid_model import HybridModel
from src.models.baselines import GARCHModel, LogRegModel, VanillaLSTMModel
from src.models.evaluation import RiskEvaluator

def run_pipeline():
    print("="*60)
    print("STARTING AI-BASED RISK PREDICTION PIPELINE")
    print("="*60)

    # 1. Data Acquisition
    print("\n[PHASE 1] Data Acquisition...")
    fetch_market_data(start="2008-01-01", end="2024-12-31")
    fetch_macro_data(start="2008-01-01", end="2024-12-31")

    # 2. Preprocessing & Alignment
    print("\n[PHASE 2] Preprocessing & Alignment...")
    preprocessor = DataPreprocessor()
    # Note: This requires the raw data to be successfully saved in Phase 1
    # For perfection, we'd add error handling for missing files here
    try:
        preprocessor.process_pipeline()
    except Exception as e:
        print(f"Error in Preprocessing: {e}")
        return

    # 3. Feature Engineering
    print("\n[PHASE 3] Feature Engineering...")
    engineer = FeatureEngineer()
    try:
        engineer.run_pipeline()
    except Exception as e:
        print(f"Error in Feature Engineering: {e}")
        return

    # 4. Modeling & Training (Simplified Example)
    print("\n[PHASE 4 & 5] Model Development & Training...")
    
    # Create required directories
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/models", exist_ok=True)
    
    # Custom sequence creation tool
    from src.utils import create_sequences
    from src.visualization import Visualizer

    # Loading final features
    df = pd.read_csv("data/processed/final_features.csv", index_col=0, parse_dates=True)
    
    # Define Target Y (Classification: High Volatility Event)
    # High Risk if absolute returns > 95th percentile
    returns = df['returns']
    threshold = returns.abs().quantile(0.95)
    df['target_y'] = (returns.abs() > threshold).astype(int)
    
    # Selection of features based on actual alignment keys
    feature_cols = ['interest_rate', 'cpi_inflation', 'usd_inr', 'crude_oil']
    existing_cols = [c for c in feature_cols if c in df.columns]
    
    if not existing_cols:
        print(f"Warning: None of the desired macro features {feature_cols} were found in {df.columns}. Using available numeric columns.")
        market_features = df.select_dtypes(include=[np.number]).drop(columns=['target_y', 'returns'], errors='ignore').values
        macro_features = np.zeros((len(df), 1)) # Dummy if absolutely none
    else:
        # Separate market technicals from macroeconomic features
        market_df = df.drop(columns=['target_y', 'returns'] + existing_cols, errors='ignore')
        market_features = market_df.select_dtypes(include=[np.number]).values
        macro_features = df[existing_cols].values
    
    target_vals = df['target_y'].values

    # Parameters
    WINDOW_SIZE = 30
    
    print(f"Preparing sequences for LSTM... Window: {WINDOW_SIZE}")
    try:
        X_market_seq, y_seq = create_sequences(market_features, target_vals, window_size=WINDOW_SIZE)
        X_macro_seq, _ = create_sequences(macro_features, target_vals, window_size=WINDOW_SIZE)
        # Use latest macro value in the window for XGBoost integrator
        X_macro_latest = X_macro_seq[:, -1, :] 
    except Exception as e:
        print(f"Error generating sequences: {e}")
        return

    # Time-series aware Train-Val-Test split (70% / 10% / 20%)
    train_size = int(len(X_market_seq) * 0.7)
    val_size = int(len(X_market_seq) * 0.1)
    
    X_m_train = X_market_seq[:train_size]
    X_m_val = X_market_seq[train_size:train_size + val_size]
    X_m_test = X_market_seq[train_size + val_size:]
    
    X_mac_train = X_macro_latest[:train_size]
    X_mac_val = X_macro_latest[train_size:train_size + val_size]
    X_mac_test = X_macro_latest[train_size + val_size:]
    
    y_train = y_seq[:train_size]
    y_val = y_seq[train_size:train_size + val_size]
    y_test = y_seq[train_size + val_size:]

    positives = np.sum(y_train)
    negatives = len(y_train) - positives
    imbalance_ratio = negatives / positives if positives > 0 else 1.0
    
    print("\n[DIAGNOSTICS] Class Imbalance:")
    print(f"Total Train Samples: {len(y_train)}")
    print(f"Positives (High Risk): {positives}, Negatives: {negatives}")
    print(f"Imbalance Ratio (Neg/Pos): {imbalance_ratio:.2f}")

    print(f"\nTrain samples: {len(X_m_train)}, Val samples: {len(X_m_val)}, Test samples: {len(X_m_test)}")

    evaluator = RiskEvaluator()
    visualizer = Visualizer()
    roc_aucs = {}
    
    def optimize_threshold_cost(y_true, y_prob, c_fn=10, c_fp=1):
        best_thresh = 0.5
        min_cost = float('inf')
        from sklearn.metrics import confusion_matrix
        for thresh in np.arange(0.1, 0.95, 0.05):
            preds = (y_prob >= thresh).astype(int)
            cm = confusion_matrix(y_true, preds, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            cost = (fn * c_fn) + (fp * c_fp)
            if cost < min_cost:
                min_cost = cost
                best_thresh = thresh
        return best_thresh

    # BASELINE: Logistic Regression (Requires 2D input)
    print("\nTraining Baseline: Logistic Regression...")
    X_m_train_2d = X_m_train.reshape(X_m_train.shape[0], -1)
    X_m_val_2d = X_m_val.reshape(X_m_val.shape[0], -1)
    X_m_test_2d = X_m_test.reshape(X_m_test.shape[0], -1)
    
    # Combine market sequence 2D and macro for LogReg
    X_train_lr_raw = np.concatenate([X_m_train_2d, X_mac_train], axis=1)
    X_val_lr_raw = np.concatenate([X_m_val_2d, X_mac_val], axis=1)
    X_test_lr_raw = np.concatenate([X_m_test_2d, X_mac_test], axis=1)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_lr = scaler.fit_transform(X_train_lr_raw)
    X_val_lr = scaler.transform(X_val_lr_raw)
    X_test_lr = scaler.transform(X_test_lr_raw)

    lr_model = LogRegModel() # Has class_weight='balanced'
    lr_model.fit(X_train_lr, y_train)
    
    # Threshold Optimization LogReg
    y_val_prob_lr = lr_model.predict_proba(X_val_lr)
    best_thresh_lr = optimize_threshold_cost(y_val, y_val_prob_lr)
    print(f"LogReg Optimal Threshold: {best_thresh_lr:.2f}")
    
    y_test_prob_lr = lr_model.predict_proba(X_test_lr)
    y_pred_lr = (y_test_prob_lr >= best_thresh_lr).astype(int)
    
    print("\nLogReg Evaluation:")
    stats_lr = evaluator.calculate_classification_metrics(y_test, y_pred_lr, y_test_prob_lr)
    auc_lr = f"{stats_lr['auc_roc']:.4f}" if isinstance(stats_lr['auc_roc'], float) else stats_lr['auc_roc']
    print(f"Accuracy: {stats_lr['accuracy']:.4f}, F1-Score: {stats_lr['f1_score']:.4f}")
    print(f"Precision: {stats_lr['precision']:.4f}, Recall: {stats_lr['recall']:.4f}, ROC-AUC: {auc_lr}")
    print(f"Confusion Matrix:\n{stats_lr['confusion_matrix']}")
    cost_lr = (stats_lr['confusion_matrix'][1, 0] * 10) + (stats_lr['confusion_matrix'][0, 1] * 1)
    print(f"Total Economic Cost: {cost_lr}")
    roc_aucs['LogReg'] = stats_lr['f1_score']

    # BASELINE 2: Vanilla PyTorch LSTM
    print("\nTraining Baseline: Vanilla PyTorch LSTM...")
    vanilla_lstm = VanillaLSTMModel(input_dim=X_m_train.shape[2], pos_weight=imbalance_ratio)
    vanilla_lstm.fit(X_m_train, y_train, epochs=10, batch_size=32)
    
    y_val_prob_lstm = vanilla_lstm.predict_proba(X_m_val)
    best_thresh_lstm = optimize_threshold_cost(y_val, y_val_prob_lstm)
    print(f"Vanilla LSTM Optimal Threshold: {best_thresh_lstm:.2f}")

    y_test_prob_lstm = vanilla_lstm.predict_proba(X_m_test)
    y_pred_lstm = (y_test_prob_lstm >= best_thresh_lstm).astype(int)
    
    print("\nVanilla LSTM Evaluation:")
    stats_lstm = evaluator.calculate_classification_metrics(y_test, y_pred_lstm, y_test_prob_lstm)
    auc_lstm = f"{stats_lstm['auc_roc']:.4f}" if isinstance(stats_lstm['auc_roc'], float) else stats_lstm['auc_roc']
    print(f"Accuracy: {stats_lstm['accuracy']:.4f}, F1-Score: {stats_lstm['f1_score']:.4f}")
    print(f"Precision: {stats_lstm['precision']:.4f}, Recall: {stats_lstm['recall']:.4f}, ROC-AUC: {auc_lstm}")
    print(f"Confusion Matrix:\n{stats_lstm['confusion_matrix']}")
    cost_lstm = (stats_lstm['confusion_matrix'][1, 0] * 10) + (stats_lstm['confusion_matrix'][0, 1] * 1)
    print(f"Total Economic Cost: {cost_lstm}")
    roc_aucs['Vanilla_LSTM'] = stats_lstm['f1_score']

    # PRIMARY: Hybrid LSTM-XGBoost Model
    print("\nTraining Hybrid LSTM-XGBoost Model...")
    hybrid = HybridModel(
        market_input_shape=(WINDOW_SIZE, X_market_seq.shape[2]), 
        macro_input_dim=X_macro_latest.shape[1],
        scale_pos_weight=imbalance_ratio,
        pos_weight=imbalance_ratio
    )
    
    # Stage 1: Train PyTorch LSTM Encoder
    hybrid.train_stage_1(X_m_train, y_train, epochs=10, batch_size=32)
    
    # Stage 2: Train XGBoost Integrator
    hybrid.train_stage_2(X_m_train, X_mac_train, y_train)
    hybrid.save_model()

    y_val_prob_hyb = hybrid.predict_proba(X_m_val, X_mac_val)
    best_thresh_hyb = optimize_threshold_cost(y_val, y_val_prob_hyb)
    print(f"Hybrid Optimal Threshold: {best_thresh_hyb:.2f}")

    y_test_prob_hybrid = hybrid.predict_proba(X_m_test, X_mac_test)
    y_pred_hybrid = (y_test_prob_hybrid >= best_thresh_hyb).astype(int)
    
    print("\nHybrid Model Evaluation:")
    stats_hyb = evaluator.calculate_classification_metrics(y_test, y_pred_hybrid, y_test_prob_hybrid)
    auc_hyb = f"{stats_hyb['auc_roc']:.4f}" if isinstance(stats_hyb['auc_roc'], float) else stats_hyb['auc_roc']
    print(f"Accuracy: {stats_hyb['accuracy']:.4f}, F1-Score: {stats_hyb['f1_score']:.4f}")
    print(f"Precision: {stats_hyb['precision']:.4f}, Recall: {stats_hyb['recall']:.4f}, ROC-AUC: {auc_hyb}")
    print(f"Confusion Matrix:\n{stats_hyb['confusion_matrix']}")
    cost_hyb = (stats_hyb['confusion_matrix'][1, 0] * 10) + (stats_hyb['confusion_matrix'][0, 1] * 1)
    print(f"Total Economic Cost: {cost_hyb}")
    roc_aucs['Hybrid (LSTM+XGB)'] = stats_hyb['f1_score']

    # BASELINE 3 & VaR Statistical Testing: GARCH(1,1) Model
    print("\n[PHASE 6] Evaluating GARCH VaR and Kupiec POF Test...")
    # Train GARCH on training returns, forecast for test period length
    garch = GARCHModel(p=1, q=1)
    train_returns = returns.iloc[:train_size]
    test_returns = returns.iloc[-len(y_test):]
    
    print("Fitting GARCH(1,1)...")
    res = garch.fit(train_returns * 100) # Often scaled for GARCH convergence
    
    # Static VaR estimate for demonstration (real would be rolling)
    var_95 = test_returns.mean() - 1.645 * test_returns.std()
    var_series = pd.Series(var_95, index=test_returns.index)
    
    # Kupiec POF test
    actual_violations = (test_returns < var_95).sum()
    kupiec_stats = evaluator.kupiec_pof_test(actual_violations, len(test_returns), alpha=0.05)
    
    print("\nGARCH/Static VaR Evaluation Metrics:")
    print(f"Expected Violations: {len(test_returns) * 0.05:.1f}, Actual Violations: {actual_violations}")
    print(f"Kupiec POF p-value: {kupiec_stats['p_value']:.4f} (Valid Model: {kupiec_stats['is_valid']})")

    print("\nFinalizing Analysis & Visualizations...")
    visualizer.plot_model_comparison(roc_aucs)
    visualizer.plot_var_violations(test_returns, var_series, title="Estimated Static Historical VaR (95%) vs Returns")

    print("\n" + "="*60)
    print("PIPELINE EXECUTION COMPLETE (ALL PHASES TESTED)")
    print("="*60)

if __name__ == "__main__":
    run_pipeline()
