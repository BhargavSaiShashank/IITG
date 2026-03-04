import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

class Visualizer:
    def __init__(self, output_dir="outputs/plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def plot_var_violations(self, returns, var_level, title="VaR Backtesting"):
        """Plots returns vs VaR with violation markers."""
        plt.figure(figsize=(12, 6))
        plt.plot(returns.index, returns, label='Returns', color='blue', alpha=0.5)
        plt.plot(returns.index, var_level, label='VaR (95%)', color='red', linestyle='--')
        
        violations = returns < var_level
        plt.scatter(returns.index[violations], returns[violations], color='black', label='Violations', zorder=5)
        
        plt.title(title)
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, "var_backtest.png"))
        plt.close()

    def plot_model_comparison(self, metrics_dict):
        """
        metrics_dict: {'ModelA': 0.75, 'ModelB': 0.82}
        Useful for AUC-ROC or F1 comparisons.
        """
        df = pd.DataFrame(list(metrics_dict.items()), columns=['Model', 'MetricValue'])
        plt.figure(figsize=(10, 5))
        sns.barplot(data=df, x='Model', y='MetricValue', hue='Model', palette='viridis', legend=False)
        plt.title("Model Performance Comparison")
        plt.ylim(0, 1.0)
        plt.savefig(os.path.join(self.output_dir, "model_comparison.png"))
        plt.close()

if __name__ == "__main__":
    print("Visualizer module ready.")
