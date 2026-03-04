import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, mean_squared_error, r2_score
from scipy.stats import chi2

class RiskEvaluator:
    @staticmethod
    def calculate_classification_metrics(y_true, y_pred, y_prob=None):
        """Calculates F1, Precision, Recall, Accuracy, AUC-ROC, and Confusion Matrix."""
        from sklearn.metrics import accuracy_score, confusion_matrix
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        auc = roc_auc_score(y_true, y_prob) if y_prob is not None else "N/A"
        
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score': report['macro avg']['f1-score'],
            'precision': report['macro avg']['precision'],
            'recall': report['macro avg']['recall'],
            'auc_roc': auc,
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

    @staticmethod
    def calculate_var_metrics(actual_returns, predicted_var):
        """Calculates RMSE and Violation Rate for VaR."""
        violations = (actual_returns < predicted_var).astype(int)
        violation_rate = np.mean(violations)
        
        rmse = np.sqrt(mean_squared_error(actual_returns, predicted_var))
        r2 = r2_score(actual_returns, predicted_var)
        
        return {
            'violation_rate': violation_rate,
            'rmse': rmse,
            'r2': r2,
            'total_violations': np.sum(violations)
        }

    @staticmethod
    def kupiec_pof_test(actual_violations, total_observations, alpha=0.05):
        """
        Kupiec Proportion of Failures (POF) Likelihood Ratio Test.
        Tests if the observed violation rate matches the target alpha.
        """
        N = total_observations
        x = actual_violations
        p = alpha
        
        if x == 0: return 1.0 # Trivial case
        
        # Likelihood Ratio Statistic
        term1 = (1 - p)**(N - x) * p**x
        term2 = (1 - (x/N))**(N - x) * (x/N)**x
        
        lr_pof = -2 * np.log(term1 / term2)
        
        # p-value from Chi-square distribution with 1 DOF
        p_val = 1 - chi2.cdf(lr_pof, df=1)
        
        return {
            'lr_statistic': lr_pof,
            'p_value': p_val,
            'is_valid': p_val >= 0.05 # Model accepted if p-val >= 0.05
        }

if __name__ == "__main__":
    print("Risk evaluator and Kupiec test module initialized.")
