import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import time
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from datasets import load_from_disk

print("="*60)
print("Q-1: Ablation Studies")
print("="*60)

# Load original data
dataset = load_from_disk("./MUTAG_data")
train_data = dataset['train']

# Helper functions from previous script
def convert_to_networkx(graph_data):
    import networkx as nx
    G = nx.Graph()
    num_nodes = graph_data['num_nodes']
    node_feat = graph_data['node_feat']
    for i in range(num_nodes):
        atom_type = node_feat[i].index(1.0) if 1.0 in node_feat[i] else 0
        G.add_node(i, label=atom_type)
    edge_index = graph_data['edge_index']
    edge_attr = graph_data['edge_attr']
    for i in range(len(edge_index[0])):
        src = edge_index[0][i]
        dst = edge_index[1][i]
        bond_type = edge_attr[i].index(1.0) if 1.0 in edge_attr[i] else 0
        G.add_edge(src, dst, label=bond_type)
    return G

def extract_edge_patterns(graph_list, min_support=0.3):
    pattern_counts = defaultdict(int)
    total_graphs = len(graph_list)
    for idx, G in graph_list:
        seen_patterns = set()
        for u, v, data in G.edges(data=True):
            node_u_label = G.nodes[u]['label']
            node_v_label = G.nodes[v]['label']
            edge_label = data.get('label', 0)
            pattern = tuple(sorted([node_u_label, node_v_label]) + [edge_label])
            if pattern not in seen_patterns:
                pattern_counts[pattern] += 1
                seen_patterns.add(pattern)
        for node in G.nodes():
            degree = G.degree(node)
            node_label = G.nodes[node]['label']
            pattern = ('node', node_label, degree)
            if pattern not in seen_patterns:
                pattern_counts[pattern] += 1
                seen_patterns.add(pattern)
    min_count = int(total_graphs * min_support)
    frequent_patterns = {p: c for p, c in pattern_counts.items() if c >= min_count}
    return frequent_patterns

def create_feature_vector(graph, pattern_list):
    features = []
    G = graph
    for pattern in pattern_list:
        count = 0
        if pattern[0] == 'node':
            node_label, degree = pattern[1], pattern[2]
            for node in G.nodes():
                if G.nodes[node]['label'] == node_label and G.degree(node) == degree:
                    count += 1
        else:
            for u, v, data in G.edges(data=True):
                node_u_label = G.nodes[u]['label']
                node_v_label = G.nodes[v]['label']
                edge_label = data.get('label', 0)
                edge_pattern = tuple(sorted([node_u_label, node_v_label]) + [edge_label])
                if edge_pattern == pattern:
                    count += 1
        features.append(count)
    return features

# Prepare graphs
class_0_graphs = []
class_1_graphs = []
for idx, graph in enumerate(train_data):
    label = graph['y'][0]
    nx_graph = convert_to_networkx(graph)
    if label == 0:
        class_0_graphs.append((idx, nx_graph))
    else:
        class_1_graphs.append((idx, nx_graph))

print(f"\nLoaded {len(class_0_graphs)} Class 0 and {len(class_1_graphs)} Class 1 graphs")

# ABLATION 1: Different Support Thresholds
print("\n" + "="*60)
print("ABLATION 1: Testing Different Support Thresholds")
print("="*60)

support_thresholds = [0.2, 0.3, 0.4, 0.5]
support_results = []

for min_sup in support_thresholds:
    print(f"\n[Testing support={min_sup}]")
    
    # Mine patterns
    start_time = time.time()
    patterns_c0 = extract_edge_patterns(class_0_graphs, min_sup)
    patterns_c1 = extract_edge_patterns(class_1_graphs, min_sup)
    all_patterns = list(set(list(patterns_c0.keys()) + list(patterns_c1.keys())))
    mining_time = time.time() - start_time
    
    print(f"  Patterns found: {len(all_patterns)} (mining time: {mining_time:.3f}s)")
    
    if len(all_patterns) == 0:
        print("  ⚠️ No patterns found, skipping...")
        continue
    
    # Create features
    X, y = [], []
    for idx, graph in class_0_graphs:
        X.append(create_feature_vector(graph, all_patterns))
        y.append(0)
    for idx, graph in class_1_graphs:
        X.append(create_feature_vector(graph, all_patterns))
        y.append(1)
    X, y = np.array(X), np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train RF
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    start_time = time.time()
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - start_time
    y_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred)
    rf_f1 = f1_score(y_test, y_pred)
    
    print(f"  RF: Acc={rf_acc:.4f}, F1={rf_f1:.4f}, Time={rf_train_time:.4f}s")
    
    support_results.append({
        'support': min_sup,
        'num_patterns': len(all_patterns),
        'mining_time': mining_time,
        'rf_accuracy': rf_acc,
        'rf_f1': rf_f1,
        'rf_train_time': rf_train_time
    })

# ABLATION 2: Random Forest Hyperparameters
print("\n" + "="*60)
print("ABLATION 2: Random Forest Hyperparameters")
print("="*60)

# Use support=0.3 (baseline)
with open('gspan_patterns.pkl', 'rb') as f:
    baseline = pickle.load(f)
all_patterns = baseline['all_patterns']

X, y = [], []
for idx, graph in class_0_graphs:
    X.append(create_feature_vector(graph, all_patterns))
    y.append(0)
for idx, graph in class_1_graphs:
    X.append(create_feature_vector(graph, all_patterns))
    y.append(1)
X, y = np.array(X), np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf_params_results = []
n_estimators_list = [50, 100, 200]
max_depth_list = [5, 10, 15, None]

for n_est in n_estimators_list:
    for max_d in max_depth_list:
        print(f"\n[Testing n_estimators={n_est}, max_depth={max_d}]")
        
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=max_d, random_state=42)
        start_time = time.time()
        rf.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        y_pred = rf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"  Acc={acc:.4f}, F1={f1:.4f}, Time={train_time:.4f}s")
        
        rf_params_results.append({
            'n_estimators': n_est,
            'max_depth': max_d if max_d else 'None',
            'accuracy': acc,
            'f1_score': f1,
            'train_time': train_time
        })

# ABLATION 3: SVM Hyperparameters
print("\n" + "="*60)
print("ABLATION 3: SVM Hyperparameters")
print("="*60)

svm_params_results = []
C_values = [0.1, 1.0, 10.0]
kernels = ['linear', 'rbf', 'poly']

for C in C_values:
    for kernel in kernels:
        print(f"\n[Testing C={C}, kernel={kernel}]")
        
        try:
            svm = SVC(kernel=kernel, C=C, probability=True, random_state=42)
            start_time = time.time()
            svm.fit(X_train, y_train)
            train_time = time.time() - start_time
            
            y_pred = svm.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            print(f"  Acc={acc:.4f}, F1={f1:.4f}, Time={train_time:.4f}s")
            
            svm_params_results.append({
                'C': C,
                'kernel': kernel,
                'accuracy': acc,
                'f1_score': f1,
                'train_time': train_time
            })
        except Exception as e:
            print(f"  ⚠️ Error: {e}")

# Save results
print("\n" + "="*60)
print("Saving ablation results...")
print("="*60)

ablation_results = {
    'support_threshold': support_results,
    'rf_hyperparams': rf_params_results,
    'svm_hyperparams': svm_params_results
}

with open('q1_ablation_results.pkl', 'wb') as f:
    pickle.dump(ablation_results, f)

# Create visualizations
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Support threshold impact
df_support = pd.DataFrame(support_results)
axes[0].plot(df_support['support'], df_support['rf_accuracy'], 'o-', label='Accuracy', linewidth=2)
axes[0].plot(df_support['support'], df_support['rf_f1'], 's-', label='F1-Score', linewidth=2)
axes[0].set_xlabel('Support Threshold')
axes[0].set_ylabel('Score')
axes[0].set_title('Impact of Support Threshold on RF Performance')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Number of patterns vs support
ax2 = axes[0].twinx()
ax2.plot(df_support['support'], df_support['num_patterns'], 'r^-', label='Num Patterns', alpha=0.5)
ax2.set_ylabel('Number of Patterns', color='r')
ax2.tick_params(axis='y', labelcolor='r')

# Plot 3: RF hyperparameters
df_rf = pd.DataFrame(rf_params_results)
grouped = df_rf.groupby('n_estimators')['accuracy'].max()
axes[1].bar(range(len(grouped)), grouped.values)
axes[1].set_xticks(range(len(grouped)))
axes[1].set_xticklabels(grouped.index)
axes[1].set_xlabel('n_estimators')
axes[1].set_ylabel('Best Accuracy')
axes[1].set_title('RF: n_estimators Impact')
axes[1].grid(True, alpha=0.3)

# Plot 4: SVM C parameter
df_svm = pd.DataFrame(svm_params_results)
for kernel in df_svm['kernel'].unique():
    subset = df_svm[df_svm['kernel'] == kernel]
    axes[2].plot(subset['C'], subset['accuracy'], 'o-', label=kernel, linewidth=2)
axes[2].set_xscale('log')
axes[2].set_xlabel('C Parameter')
axes[2].set_ylabel('Accuracy')
axes[2].set_title('SVM: C Parameter Impact')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('q1_ablation_plots.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: q1_ablation_plots.png")

# Summary tables
print("\n" + "="*60)
print("ABLATION STUDY SUMMARY")
print("="*60)

print("\n1. Support Threshold Results:")
print(pd.DataFrame(support_results).to_string(index=False))

print("\n2. Best RF Hyperparameters:")
df_rf_sorted = pd.DataFrame(rf_params_results).sort_values('f1_score', ascending=False)
print(df_rf_sorted.head(5).to_string(index=False))

print("\n3. Best SVM Hyperparameters:")
df_svm_sorted = pd.DataFrame(svm_params_results).sort_values('f1_score', ascending=False)
print(df_svm_sorted.head(5).to_string(index=False))

print("\n" + "="*60)
print("✅ Q-1 Ablation Studies Complete!")
print("="*60)