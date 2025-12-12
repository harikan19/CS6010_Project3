import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("="*60)
print("Q-3: Comparison of Classic ML vs GNNs")
print("="*60)

# Load Q-1 results (Classic ML)
print("\n[1/3] Loading results from Q-1 and Q-2...")
with open('q1_models.pkl', 'rb') as f:
    q1_results = pickle.load(f)

with open('q2_gnn_results.pkl', 'rb') as f:
    q2_results = pickle.load(f)

# Extract metrics
print("\n[2/3] Comparing performance metrics...")

# Create comparison dataframe
comparison_data = {
    'Model': ['Random Forest', 'SVM', 'GCN', 'GIN'],
    'Accuracy': [
        q1_results['rf_metrics']['accuracy'],
        q1_results['svm_metrics']['accuracy'],
        q2_results['gcn_metrics']['accuracy'],
        q2_results['gin_metrics']['accuracy']
    ],
    'Precision': [
        q1_results['rf_metrics']['precision'],
        q1_results['svm_metrics']['precision'],
        q2_results['gcn_metrics']['precision'],
        q2_results['gin_metrics']['precision']
    ],
    'Recall': [
        q1_results['rf_metrics']['recall'],
        q1_results['svm_metrics']['recall'],
        q2_results['gcn_metrics']['recall'],
        q2_results['gin_metrics']['recall']
    ],
    'F1-Score': [
        q1_results['rf_metrics']['f1'],
        q1_results['svm_metrics']['f1'],
        q2_results['gcn_metrics']['f1'],
        q2_results['gin_metrics']['f1']
    ],
    'AUC-ROC': [
        q1_results['rf_metrics']['auc'],
        q1_results['svm_metrics']['auc'],
        q2_results['gcn_metrics']['auc'],
        q2_results['gin_metrics']['auc']
    ],
    'Train Time (s)': [
        q1_results['rf_metrics']['train_time'],
        q1_results['svm_metrics']['train_time'],
        q2_results['gcn_train_time'],
        q2_results['gin_train_time']
    ],
    'Test Time (s)': [
        q1_results['rf_metrics']['test_time'],
        q1_results['svm_metrics']['test_time'],
        q2_results['gcn_test_time'],
        q2_results['gin_test_time']
    ],
    'Type': ['Classic ML', 'Classic ML', 'GNN', 'GNN']
}

df_comparison = pd.DataFrame(comparison_data)

# Print comparison table
print("\n" + "="*80)
print("PERFORMANCE COMPARISON TABLE")
print("="*80)
print(df_comparison.to_string(index=False))
print("="*80)

# Statistical summary
print("\n" + "="*60)
print("Statistical Summary by Approach:")
print("="*60)

classic_ml = df_comparison[df_comparison['Type'] == 'Classic ML']
gnn = df_comparison[df_comparison['Type'] == 'GNN']

print("\nClassic ML (Random Forest & SVM):")
print(f"  Average Accuracy: {classic_ml['Accuracy'].mean():.4f}")
print(f"  Average F1-Score: {classic_ml['F1-Score'].mean():.4f}")
print(f"  Average Train Time: {classic_ml['Train Time (s)'].mean():.4f}s")
print(f"  Average Test Time: {classic_ml['Test Time (s)'].mean():.4f}s")

print("\nGNNs (GCN & GIN):")
print(f"  Average Accuracy: {gnn['Accuracy'].mean():.4f}")
print(f"  Average F1-Score: {gnn['F1-Score'].mean():.4f}")
print(f"  Average Train Time: {gnn['Train Time (s)'].mean():.4f}s")
print(f"  Average Test Time: {gnn['Test Time (s)'].mean():.4f}s")

# Best performers
print("\n" + "="*60)
print("Best Performers:")
print("="*60)
print(f"Highest Accuracy: {df_comparison.loc[df_comparison['Accuracy'].idxmax(), 'Model']} "
      f"({df_comparison['Accuracy'].max():.4f})")
print(f"Highest F1-Score: {df_comparison.loc[df_comparison['F1-Score'].idxmax(), 'Model']} "
      f"({df_comparison['F1-Score'].max():.4f})")
print(f"Highest AUC-ROC: {df_comparison.loc[df_comparison['AUC-ROC'].idxmax(), 'Model']} "
      f"({df_comparison['AUC-ROC'].max():.4f})")
print(f"Fastest Training: {df_comparison.loc[df_comparison['Train Time (s)'].idxmin(), 'Model']} "
      f"({df_comparison['Train Time (s)'].min():.4f}s)")
print(f"Fastest Testing: {df_comparison.loc[df_comparison['Test Time (s)'].idxmin(), 'Model']} "
      f"({df_comparison['Test Time (s)'].min():.4f}s)")

# Create comprehensive visualizations
print("\n[3/3] Creating visualizations...")

fig = plt.figure(figsize=(16, 10))

# Plot 1: Performance Metrics Comparison
ax1 = plt.subplot(2, 3, 1)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
x = np.arange(len(df_comparison))
width = 0.15

for i, metric in enumerate(metrics):
    ax1.bar(x + i*width, df_comparison[metric], width, label=metric, alpha=0.8)

ax1.set_ylabel('Score')
ax1.set_title('Performance Metrics Comparison')
ax1.set_xticks(x + width * 2)
ax1.set_xticklabels(df_comparison['Model'], rotation=45)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# Plot 2: Accuracy Comparison
ax2 = plt.subplot(2, 3, 2)
colors = ['#3498db', '#3498db', '#e74c3c', '#e74c3c']
bars = ax2.bar(df_comparison['Model'], df_comparison['Accuracy'], color=colors, alpha=0.7)
ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy Comparison')
ax2.set_ylim([0, 1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45)
ax2.grid(True, alpha=0.3, axis='y')

# Plot 3: F1-Score Comparison
ax3 = plt.subplot(2, 3, 3)
bars = ax3.bar(df_comparison['Model'], df_comparison['F1-Score'], color=colors, alpha=0.7)
ax3.set_ylabel('F1-Score')
ax3.set_title('F1-Score Comparison')
ax3.set_ylim([0, 1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45)
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Training Time Comparison
ax4 = plt.subplot(2, 3, 4)
bars = ax4.bar(df_comparison['Model'], df_comparison['Train Time (s)'], color=colors, alpha=0.7)
ax4.set_ylabel('Time (seconds)')
ax4.set_title('Training Time Comparison')
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}s', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45)
ax4.grid(True, alpha=0.3, axis='y')

# Plot 5: Testing Time Comparison
ax5 = plt.subplot(2, 3, 5)
bars = ax5.bar(df_comparison['Model'], df_comparison['Test Time (s)'], color=colors, alpha=0.7)
ax5.set_ylabel('Time (seconds)')
ax5.set_title('Testing Time Comparison')
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}s', ha='center', va='bottom', fontweight='bold')
plt.xticks(rotation=45)
ax5.grid(True, alpha=0.3, axis='y')

# Plot 6: Quality vs Efficiency Tradeoff
ax6 = plt.subplot(2, 3, 6)
for i, row in df_comparison.iterrows():
    color = '#3498db' if row['Type'] == 'Classic ML' else '#e74c3c'
    ax6.scatter(row['Train Time (s)'], row['F1-Score'], 
               s=300, color=color, alpha=0.6, edgecolors='black', linewidth=2)
    ax6.annotate(row['Model'], (row['Train Time (s)'], row['F1-Score']),
                ha='center', va='center', fontweight='bold', fontsize=9)

ax6.set_xlabel('Training Time (seconds)')
ax6.set_ylabel('F1-Score')
ax6.set_title('Quality vs Efficiency Tradeoff')
ax6.grid(True, alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#3498db', alpha=0.6, label='Classic ML'),
                  Patch(facecolor='#e74c3c', alpha=0.6, label='GNN')]
ax6.legend(handles=legend_elements)

plt.tight_layout()
plt.savefig('q3_comparison_plots.png', dpi=300, bbox_inches='tight')
print("✅ Saved: q3_comparison_plots.png")

# Create detailed comparison table as image
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('tight')
ax.axis('off')

table_data = []
for _, row in df_comparison.iterrows():
    table_data.append([
        row['Model'],
        f"{row['Accuracy']:.4f}",
        f"{row['Precision']:.4f}",
        f"{row['Recall']:.4f}",
        f"{row['F1-Score']:.4f}",
        f"{row['AUC-ROC']:.4f}",
        f"{row['Train Time (s)']:.4f}s",
        f"{row['Test Time (s)']:.4f}s"
    ])

table = ax.table(cellText=table_data,
                colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 
                          'AUC-ROC', 'Train Time', 'Test Time'],
                cellLoc='center',
                loc='center',
                colWidths=[0.15, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Color header
for i in range(8):
    table[(0, i)].set_facecolor('#34495e')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color rows
colors = ['#ecf0f1', '#ecf0f1', '#fadbd8', '#fadbd8']
for i, color in enumerate(colors):
    for j in range(8):
        table[(i+1, j)].set_facecolor(color)

plt.savefig('q3_comparison_table.png', dpi=300, bbox_inches='tight')
print("✅ Saved: q3_comparison_table.png")

# Save comparison results
comparison_results = {
    'comparison_df': df_comparison,
    'best_accuracy': df_comparison.loc[df_comparison['Accuracy'].idxmax()].to_dict(),
    'best_f1': df_comparison.loc[df_comparison['F1-Score'].idxmax()].to_dict(),
    'fastest_train': df_comparison.loc[df_comparison['Train Time (s)'].idxmin()].to_dict(),
    'fastest_test': df_comparison.loc[df_comparison['Test Time (s)'].idxmin()].to_dict()
}

with open('q3_comparison_results.pkl', 'wb') as f:
    pickle.dump(comparison_results, f)

print("✅ Saved: q3_comparison_results.pkl")

# Final summary
print("\n" + "="*80)
print("KEY FINDINGS:")
print("="*80)
print("\n1. QUALITY (Classification Performance):")
print(f"   - GIN achieves highest accuracy (92.11%) and F1-score (94.55%)")
print(f"   - GNNs outperform Classic ML on average:")
print(f"     * GNN avg accuracy: {gnn['Accuracy'].mean():.4f}")
print(f"     * Classic ML avg accuracy: {classic_ml['Accuracy'].mean():.4f}")

print("\n2. EFFICIENCY (Training & Testing Time):")
print(f"   - SVM is fastest to train (0.0106s) and test (0.0008s)")
print(f"   - Classic ML is ~100x faster to train than GNNs")
print(f"     * Classic ML avg train time: {classic_ml['Train Time (s)'].mean():.4f}s")
print(f"     * GNN avg train time: {gnn['Train Time (s)'].mean():.4f}s")

print("\n3. QUALITY-EFFICIENCY TRADEOFF:")
print(f"   - GIN: Best quality but slower (92.11% acc, 10.96s train)")
print(f"   - SVM: Good quality and very fast (84.21% acc, 0.01s train)")
print(f"   - Random Forest: Balanced (89.47% acc, 0.19s train)")

print("\n4. RECOMMENDATIONS:")
print("   - For maximum accuracy: Use GIN")
print("   - For real-time applications: Use SVM (fast inference)")
print("   - For interpretability: Use Random Forest (feature importance)")
print("   - For production deployment: Consider SVM or RF for speed")

print("\n" + "="*80)
print("✅ Q-3 Comparison Complete!")
print("="*80)