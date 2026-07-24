import os
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df, output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    print("Performing EDA...")
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    

    
    print("EDA complete. Plots saved to 'figures/'.")
