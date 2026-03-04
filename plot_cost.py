import matplotlib.pyplot as plt
import numpy as np
import os

def plot_cost_sensitivity():
    # C_FN array
    c_fn_vals = np.linspace(1, 40, 400)
    c_fp = 1

    # Confusion matrix values
    # LogReg: FN=20, FP=20
    fn_lr, fp_lr = 20, 20
    cost_lr = fn_lr * c_fn_vals + fp_lr * c_fp

    # LSTM: FN=22, FP=0
    fn_lstm, fp_lstm = 22, 0
    cost_lstm = fn_lstm * c_fn_vals + fp_lstm * c_fp

    # Hybrid: FN=7, FP=182
    fn_hyb, fp_hyb = 7, 182
    cost_hyb = fn_hyb * c_fn_vals + fp_hyb * c_fp

    plt.figure(figsize=(10, 6))
    plt.plot(c_fn_vals, cost_lr, label='Logistic Regression', color='blue', linewidth=2)
    plt.plot(c_fn_vals, cost_lstm, label='Vanilla LSTM', color='green', linestyle='--', linewidth=2)
    plt.plot(c_fn_vals, cost_hyb, label='Hybrid (LSTM-XGBoost)', color='red', linewidth=2)

    # Calculate intersections
    # Hybrid vs LogReg: 7x + 182 = 20x + 20 => 13x = 162 => x = 12.46
    intersect_lr_hyb = 162 / 13
    
    # Hybrid vs LSTM: 7x + 182 = 22x + 0 => 15x = 182 => x = 12.13
    intersect_lstm_hyb = 182 / 15

    plt.axvline(x=intersect_lr_hyb, color='gray', linestyle=':', label=f'Hybrid outperforms LogReg at C_FN ~ {intersect_lr_hyb:.2f}')
    
    plt.scatter([intersect_lr_hyb], [fn_lr * intersect_lr_hyb + fp_lr], color='black', zorder=5)

    plt.title('Economic Cost Sensitivity Analysis (C_FP = 1)')
    plt.xlabel('Cost of False Negative (C_FN)')
    plt.ylabel('Total Economic Cost')
    plt.ylim(0, 1000)
    plt.xlim(0, 35)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    os.makedirs('outputs/plots', exist_ok=True)
    plt.savefig('outputs/plots/cost_sensitivity.png', dpi=300, bbox_inches='tight')
    print("Plot saved to outputs/plots/cost_sensitivity.png")

if __name__ == "__main__":
    plot_cost_sensitivity()
