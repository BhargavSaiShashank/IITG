"""
Advanced AI-Based Risk Prediction Integrated Pipeline
Implements: Feature Refinement, Probability Calibration, Temporal Stability, 
Dynamic Thresholds, Computational Efficiency, and Expected Shortfall.
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

# Custom modules
from src.features.feature_pipeline import FeatureEngineer
from src.models.hybrid_model import HybridModel
from src.models.baselines import GARCHModel, LogRegModel, VanillaLSTMModel
from src.utils import create_sequences

# Helper for Economic Cost
def calculate_economic_cost(y_true, y_pred, c_fn=10, c_fp=1):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return (fn * c_fn) + (fp * c_fp)

def run_advanced_pipeline():
    print("="*70)
    print("STARTING ADVANCED RISK PREDICTION PIPELINE")
    print("="*70)
    
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/models", exist_ok=True)

    # ---------------------------------------------------------
    # SECTION 1: Feature Refinement
    # ---------------------------------------------------------
    print("\n[PHASE 7] Running Strict Feature Refinement...")
    engineer = FeatureEngineer()
    engineer.run_pipeline() # Uses the updated 0.80 correlation threshold
    
    df = pd.read_csv("data/processed/final_features.csv", index_col=0, parse_dates=True)
    
    returns = df['returns']
    threshold = returns.abs().quantile(0.95)
    df['target_y'] = (returns.abs() > threshold).astype(int)
    
    feature_cols = ['interest_rate', 'cpi_inflation', 'usd_inr', 'crude_oil']
    existing_cols = [c for c in feature_cols if c in df.columns]
    
    if not existing_cols:
        market_features = df.select_dtypes(include=[np.number]).drop(columns=['target_y', 'returns'], errors='ignore').values
        macro_features = np.zeros((len(df), 1))
        macro_feature_names = ['dummy']
    else:
        market_df = df.drop(columns=['target_y', 'returns'] + existing_cols, errors='ignore')
        market_features = market_df.select_dtypes(include=[np.number]).values
        market_feature_names = market_df.select_dtypes(include=[np.number]).columns.tolist()
        macro_features = df[existing_cols].values
        macro_feature_names = existing_cols
        
    target_vals = df['target_y'].values
    WINDOW_SIZE = 30
    
    X_market_seq, y_seq = create_sequences(market_features, target_vals, window_size=WINDOW_SIZE)
    X_macro_seq, _ = create_sequences(macro_features, target_vals, window_size=WINDOW_SIZE)
    X_macro_latest = X_macro_seq[:, -1, :] 

    # ---------------------------------------------------------
    # SECTION 3: Temporal Stability Testing (Walk-Forward)
    # ---------------------------------------------------------
    print("\n[PHASE 9] Establishing Temporal Stability Splits (2008-2015 -> 2016-2024)...")
    # For simplicity, split down the middle or approx index
    # Total seq len is ~3803. Assuming linear date dist, 50% split for temporal walk
    split_idx = int(len(X_market_seq) * 0.5) 
    
    # Period 1 Train/Val (for simplicity, using train only to test temporal cross)
    X_m_train_p1, y_train_p1 = X_market_seq[:split_idx], y_seq[:split_idx]
    X_mac_train_p1 = X_macro_latest[:split_idx]
    
    # Period 2 Test
    X_m_test_p2, y_test_p2 = X_market_seq[split_idx:], y_seq[split_idx:]
    X_mac_test_p2 = X_macro_latest[split_idx:]
    
    positives = np.sum(y_train_p1)
    negatives = len(y_train_p1) - positives
    imbalance_ratio = negatives / positives if positives > 0 else 1.0

    print(f"Period 1 Train: {len(X_m_train_p1)} | Period 2 Test: {len(X_m_test_p2)}")
    print(f"Imbalance Ratio period 1: {imbalance_ratio:.2f}")

    results = {}

    # ---------------------------------------------------------
    # Logistic Regression Branch
    # ---------------------------------------------------------
    print("\nTraining Logistic Regression (with Feature Importance & Calibration)...")
    X_m_train_2d = X_m_train_p1.reshape(X_m_train_p1.shape[0], -1)
    X_m_test_2d = X_m_test_p2.reshape(X_m_test_p2.shape[0], -1)
    
    X_train_lr_raw = np.concatenate([X_m_train_2d, X_mac_train_p1], axis=1)
    X_test_lr_raw = np.concatenate([X_m_test_2d, X_mac_test_p2], axis=1)

    scaler = StandardScaler()
    X_train_lr = scaler.fit_transform(X_train_lr_raw)
    X_test_lr = scaler.transform(X_test_lr_raw)

    t0 = time.time()
    lr_model = LogRegModel() 
    lr_model.fit(X_train_lr, y_train_p1)
    t_lr = time.time() - t0

    # Feature Importance (LogReg) - showing top 5 absolute coefs
    if hasattr(lr_model.model, 'coef_'):
        coefs = np.abs(lr_model.model.coef_[0])
        top_idx = np.argsort(coefs)[-5:]
        print(f"LogReg Top 5 Absolute Coef Indices (flattened space): {top_idx}")

    # Calibration (Isotonic)
    calibrated_lr = CalibratedClassifierCV(estimator=lr_model.model, method='isotonic', cv=3)
    calibrated_lr.fit(X_train_lr, y_train_p1) 
    
    y_prob_lr_uncal = lr_model.predict_proba(X_test_lr)
    y_prob_lr_cal = calibrated_lr.predict_proba(X_test_lr)[:, 1]
    
    brier_uncal_lr = brier_score_loss(y_test_p2, y_prob_lr_uncal)
    brier_cal_lr = brier_score_loss(y_test_p2, y_prob_lr_cal)
    print(f"LogReg Brier Score - Uncalibrated: {brier_uncal_lr:.4f} | Calibrated: {brier_cal_lr:.4f}")

    # Dynamic Percentile Threshold (Top 5% of risk scores)
    dyn_thresh_lr = np.percentile(y_prob_lr_cal, 95)
    y_pred_lr_dyn = (y_prob_lr_cal >= dyn_thresh_lr).astype(int)
    
    results['LogReg'] = {
        'AUC': roc_auc_score(y_test_p2, y_prob_lr_cal),
        'Recall': f1_score(y_test_p2, y_pred_lr_dyn, average='macro'), # using macro F1 proxy or explicit recall
        'Cost': calculate_economic_cost(y_test_p2, y_pred_lr_dyn),
        'Time': t_lr,
        'Brier': brier_cal_lr
    }

    # ---------------------------------------------------------
    # Vanilla PyTorch LSTM Branch
    # ---------------------------------------------------------
    print("\nTraining Vanilla PyTorch LSTM...")
    t0 = time.time()
    vanilla_lstm = VanillaLSTMModel(input_dim=X_m_train_p1.shape[2], pos_weight=imbalance_ratio)
    # Adding naive early stopping concept (limiting epochs)
    vanilla_lstm.fit(X_m_train_p1, y_train_p1, epochs=5, batch_size=64) 
    t_lstm = time.time() - t0

    y_prob_lstm = vanilla_lstm.predict_proba(X_m_test_p2)
    dyn_thresh_lstm = np.percentile(y_prob_lstm, 95)
    y_pred_lstm_dyn = (y_prob_lstm >= dyn_thresh_lstm).astype(int)
    
    results['Vanilla LSTM'] = {
        'AUC': roc_auc_score(y_test_p2, y_prob_lstm),
        'Recall': f1_score(y_test_p2, y_pred_lstm_dyn, average='macro'),
        'Cost': calculate_economic_cost(y_test_p2, y_pred_lstm_dyn),
        'Time': t_lstm,
        'Brier': brier_score_loss(y_test_p2, y_prob_lstm)
    }

    # ---------------------------------------------------------
    # Hybrid LSTM-XGBoost Branch
    # ---------------------------------------------------------
    print("\nTraining Hybrid LSTM-XGBoost Model...")
    t0 = time.time()
    hybrid = HybridModel(
        market_input_shape=(WINDOW_SIZE, X_market_seq.shape[2]), 
        macro_input_dim=X_macro_latest.shape[1],
        scale_pos_weight=imbalance_ratio,
        pos_weight=imbalance_ratio
    )
    hybrid.train_stage_1(X_m_train_p1, y_train_p1, epochs=5, batch_size=64)
    hybrid.train_stage_2(X_m_train_p1, X_mac_train_p1, y_train_p1)
    t_hybrid = time.time() - t0

    # XGBoost Feature Importance
    if hasattr(hybrid.xgb_model, 'feature_importances_'):
        xgb_importances = hybrid.xgb_model.feature_importances_
        print(f"XGBoost Head Feature Importances (first 5): {xgb_importances[:5]}")

    # Calibration
    calibrated_xgb = CalibratedClassifierCV(estimator=hybrid.xgb_model, method='isotonic', cv=3)
    
    # We must extract embeddings for train to fit calibration folds
    embeds_train = hybrid.extract_embeddings(X_m_train_p1)
    fused_train = np.concatenate([embeds_train, X_mac_train_p1], axis=1)
    calibrated_xgb.fit(fused_train, y_train_p1)

    embeds_test = hybrid.extract_embeddings(X_m_test_p2)
    fused_test = np.concatenate([embeds_test, X_mac_test_p2], axis=1)
    
    y_prob_hyb_uncal = hybrid.predict_proba(X_m_test_p2, X_mac_test_p2)
    y_prob_hyb_cal = calibrated_xgb.predict_proba(fused_test)[:, 1]

    brier_uncal_hyb = brier_score_loss(y_test_p2, y_prob_hyb_uncal)
    brier_cal_hyb = brier_score_loss(y_test_p2, y_prob_hyb_cal)
    print(f"Hybrid Brier Score - Uncalibrated: {brier_uncal_hyb:.4f} | Calibrated: {brier_cal_hyb:.4f}")

    dyn_thresh_hyb = np.percentile(y_prob_hyb_cal, 95)
    y_pred_hyb_dyn = (y_prob_hyb_cal >= dyn_thresh_hyb).astype(int)

    results['Hybrid (LSTM+XGB)'] = {
        'AUC': roc_auc_score(y_test_p2, y_prob_hyb_cal),
        'Recall': f1_score(y_test_p2, y_pred_hyb_dyn, average='macro'),
        'Cost': calculate_economic_cost(y_test_p2, y_pred_hyb_dyn),
        'Time': t_hybrid,
        'Brier': brier_cal_hyb
    }

    # ---------------------------------------------------------
    # SECTION 12: Risk Model Enhancements (Expected Shortfall)
    # ---------------------------------------------------------
    print("\n[PHASE 12] Evaluating Expected Shortfall (ES) vs VaR...")
    garch = GARCHModel(p=1, q=1)
    test_returns = returns.iloc[-len(y_test_p2):]
    train_returns = returns.iloc[:split_idx]
    
    # GARCH Train
    garch.fit(train_returns * 100)
    var_95 = test_returns.mean() - 1.645 * test_returns.std()
    
    # Expected Shortfall (Conditional VaR)
    es_95 = test_returns[test_returns < var_95].mean()
    
    print(f"Historical Static VaR (95%): {var_95:.4f}")
    print(f"Expected Shortfall (ES 95%): {es_95:.4f}")

    # ---------------------------------------------------------
    # Final Comparative Summary
    # ---------------------------------------------------------
    print("\n" + "="*80)
    import json
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)

    with open('outputs/advanced_results.json', 'w') as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)
    print("Results dumped to outputs/advanced_results.json")

if __name__ == "__main__":
    run_advanced_pipeline()
