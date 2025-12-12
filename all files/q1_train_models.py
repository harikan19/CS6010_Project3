import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, confusion_matrix
import time
import matplotlib.pyplot as plt
import seaborn as sns

print("="*60)
print("Q-1: Training Classic ML Models")
print("="*60)

# Load mined patterns
print("\n[1/6] Loading mined patterns...")
with open('gspan_patterns.pkl', 'rb') as f:
    results = pickle.load(f)

all_patterns = results['all_patterns']
class_0_graphs = results['class_0_graphs']
class_1_graphs = results['class_1_graphs']

print(f"    Loaded {len(all_patterns)} unique patterns")
print(f"    Class 0: {len(class_0_graphs)} graphs")
print(f"    Class 1: {len(class_1_graphs)} graphs")

# Create feature vectors
print("\n[2/6] Creating feature vectors...")

def create_feature_vector(graph, pattern_list):
    """Count occurrences of each pattern in the graph"""
    features = []
    G = graph
    
    for pattern in pattern_list:
        count = 0
        
        if pattern[0] == 'node':  # Node pattern
            node_label, degree = pattern[1], pattern[2]
            for node in G.nodes():
                if G.nodes[node]['label'] == node_label and G.degree(node) == degree:
                    count += 1
        else:  # Edge pattern
            for u, v, data in G.edges(data=True):
                node_u_label = G.nodes[u]['label']
                node_v_label = G.nodes[v]['label']
                edge_label = data.get('label', 0)
                
                edge_pattern = tuple(sorted([node_u_label, node_v_label]) + [edge_label])
                if edge_pattern == pattern:
                    count += 1
        
        features.append(count)
    
    return features

# Build feature matrix
X = []
y = []

for idx, graph in class_0_graphs:
    features = create_feature_vector(graph, all_patterns)
    X.append(features)
    y.append(0)

for idx, graph in class_1_graphs:
    features = create_feature_vector(graph, all_patterns)
    X.append(features)
    y.append(1)

X = np.array(X)
y = np.array(y)

print(f"    Feature matrix shape: {X.shape}")
print(f"    Labels shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"    Training set: {X_train.shape[0]} samples")
print(f"    Test set: {X_test.shape[0]} samples")

# Train Random Forest
print("\n[3/6] Training Random Forest...")
start_time = time.time()
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
rf_train_time = time.time() - start_time

# Predict
start_time = time.time()
y_pred_rf = rf_model.predict(X_test)
rf_test_time = time.time() - start_time

# Metrics
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)
rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])

print(f"    Training time: {rf_train_time:.4f} seconds")
print(f"    Testing time: {rf_test_time:.4f} seconds")
print(f"    Accuracy: {rf_accuracy:.4f}")
print(f"    Precision: {rf_precision:.4f}")
print(f"    Recall: {rf_recall:.4f}")
print(f"    F1-Score: {rf_f1:.4f}")
print(f"    AUC-ROC: {rf_auc:.4f}")

# Train SVM
print("\n[4/6] Training SVM...")
start_time = time.time()
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
svm_model.fit(X_train, y_train)
svm_train_time = time.time() - start_time

# Predict
start_time = time.time()
y_pred_svm = svm_model.predict(X_test)
svm_test_time = time.time() - start_time

# Metrics
svm_accuracy = accuracy_score(y_test, y_pred_svm)
svm_precision = precision_score(y_test, y_pred_svm)
svm_recall = recall_score(y_test, y_pred_svm)
svm_f1 = f1_score(y_test, y_pred_svm)
svm_auc = roc_auc_score(y_test, svm_model.predict_proba(X_test)[:, 1])

print(f"    Training time: {svm_train_time:.4f} seconds")
print(f"    Testing time: {svm_test_time:.4f} seconds")
print(f"    Accuracy: {svm_accuracy:.4f}")
print(f"    Precision: {svm_precision:.4f}")
print(f"    Recall: {svm_recall:.4f}")
print(f"    F1-Score: {svm_f1:.4f}")
print(f"    AUC-ROC: {svm_auc:.4f}")

# Visualizations
print("\n[5/6] Creating visualizations...")

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Random Forest Confusion Matrix')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('SVM Confusion Matrix')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('q1_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("    Saved: q1_confusion_matrices.png")

# Feature importance (Random Forest)
feature_importance = rf_model.feature_importances_
top_10_idx = np.argsort(feature_importance)[-10:]

plt.figure(figsize=(10, 6))
plt.barh(range(10), feature_importance[top_10_idx])
plt.yticks(range(10), [f'Pattern {i}' for i in top_10_idx])
plt.xlabel('Feature Importance')
plt.title('Top 10 Most Important Patterns (Random Forest)')
plt.tight_layout()
plt.savefig('q1_feature_importance.png', dpi=300, bbox_inches='tight')
print("    Saved: q1_feature_importance.png")

# Save results
print("\n[6/6] Saving results...")
results = {
    'rf_metrics': {
        'accuracy': rf_accuracy, 'precision': rf_precision, 'recall': rf_recall,
        'f1': rf_f1, 'auc': rf_auc, 'train_time': rf_train_time, 'test_time': rf_test_time
    },
    'svm_metrics': {
        'accuracy': svm_accuracy, 'precision': svm_precision, 'recall': svm_recall,
        'f1': svm_f1, 'auc': svm_auc, 'train_time': svm_train_time, 'test_time': svm_test_time
    },
    'rf_model': rf_model,
    'svm_model': svm_model,
    'feature_importance': feature_importance
}

with open('q1_models.pkl', 'wb') as f:
    pickle.dump(results, f)

print("    Models and results saved to 'q1_models.pkl'")

# Summary
print("\n" + "="*60)
print("SUMMARY - Q-1 Results:")
print("="*60)
print(f"\nRandom Forest:")
print(f"  Accuracy: {rf_accuracy:.4f} | Precision: {rf_precision:.4f} | Recall: {rf_recall:.4f}")
print(f"  F1-Score: {rf_f1:.4f} | AUC-ROC: {rf_auc:.4f}")
print(f"  Train Time: {rf_train_time:.4f}s | Test Time: {rf_test_time:.4f}s")

print(f"\nSVM:")
print(f"  Accuracy: {svm_accuracy:.4f} | Precision: {svm_precision:.4f} | Recall: {svm_recall:.4f}")
print(f"  F1-Score: {svm_f1:.4f} | AUC-ROC: {svm_auc:.4f}")
print(f"  Train Time: {svm_train_time:.4f}s | Test Time: {svm_test_time:.4f}s")

print("="*60)
print("✅ Q-1 Classic ML training complete!")
print("="*60)