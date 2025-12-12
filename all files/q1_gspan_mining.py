from datasets import load_from_disk
import networkx as nx
import pickle
import time
from collections import defaultdict

print("="*60)
print("Q-1: Frequent Subgraph Mining (Simplified Approach)")
print("="*60)

# Load dataset
print("\n[1/4] Loading MUTAG dataset...")
dataset = load_from_disk("./MUTAG_data")
train_data = dataset['train']
print(f"    Loaded {len(train_data)} graphs")

# Convert MUTAG graphs to NetworkX format
def convert_to_networkx(graph_data):
    """Convert MUTAG graph format to NetworkX graph"""
    G = nx.Graph()
    
    # Add nodes with features
    num_nodes = graph_data['num_nodes']
    node_feat = graph_data['node_feat']
    for i in range(num_nodes):
        # Find which atom type (one-hot encoded)
        atom_type = node_feat[i].index(1.0) if 1.0 in node_feat[i] else 0
        G.add_node(i, label=atom_type)
    
    # Add edges
    edge_index = graph_data['edge_index']
    edge_attr = graph_data['edge_attr']
    for i in range(len(edge_index[0])):
        src = edge_index[0][i]
        dst = edge_index[1][i]
        bond_type = edge_attr[i].index(1.0) if 1.0 in edge_attr[i] else 0
        G.add_edge(src, dst, label=bond_type)
    
    return G

# Separate by class and convert to NetworkX
print("\n[2/4] Converting graphs and separating by class...")
class_0_graphs = []  # Non-mutagenic
class_1_graphs = []  # Mutagenic

for idx, graph in enumerate(train_data):
    label = graph['y'][0]
    nx_graph = convert_to_networkx(graph)
    
    if label == 0:
        class_0_graphs.append((idx, nx_graph))
    else:
        class_1_graphs.append((idx, nx_graph))

print(f"    Class 0 (Non-mutagenic): {len(class_0_graphs)} graphs")
print(f"    Class 1 (Mutagenic): {len(class_1_graphs)} graphs")

# Extract simple subgraph patterns (edges with node labels)
def extract_edge_patterns(graph_list, min_support=0.3):
    """Extract frequent edge patterns from graphs"""
    pattern_counts = defaultdict(int)
    total_graphs = len(graph_list)
    
    for idx, G in graph_list:
        seen_patterns = set()
        
        # Extract edge patterns (node_label1 - edge_label - node_label2)
        for u, v, data in G.edges(data=True):
            node_u_label = G.nodes[u]['label']
            node_v_label = G.nodes[v]['label']
            edge_label = data.get('label', 0)
            
            # Create pattern (sort to make undirected)
            pattern = tuple(sorted([node_u_label, node_v_label]) + [edge_label])
            
            if pattern not in seen_patterns:
                pattern_counts[pattern] += 1
                seen_patterns.add(pattern)
        
        # Also extract node degree patterns
        for node in G.nodes():
            degree = G.degree(node)
            node_label = G.nodes[node]['label']
            pattern = ('node', node_label, degree)
            
            if pattern not in seen_patterns:
                pattern_counts[pattern] += 1
                seen_patterns.add(pattern)
    
    # Filter by minimum support
    min_count = int(total_graphs * min_support)
    frequent_patterns = {p: c for p, c in pattern_counts.items() if c >= min_count}
    
    return frequent_patterns

# Mine patterns
min_support = 0.3
print(f"\n[3/4] Mining frequent patterns with min_support={min_support}...")

print("\n    Mining Class 0 (Non-mutagenic)...")
start_time = time.time()
patterns_class_0 = extract_edge_patterns(class_0_graphs, min_support)
time_class_0 = time.time() - start_time
print(f"    Found {len(patterns_class_0)} patterns in {time_class_0:.2f} seconds")

print("\n    Mining Class 1 (Mutagenic)...")
start_time = time.time()
patterns_class_1 = extract_edge_patterns(class_1_graphs, min_support)
time_class_1 = time.time() - start_time
print(f"    Found {len(patterns_class_1)} patterns in {time_class_1:.2f} seconds")

# Combine all patterns
all_patterns = set(list(patterns_class_0.keys()) + list(patterns_class_1.keys()))
print(f"\n    Total unique patterns: {len(all_patterns)}")

# Save results
print("\n[4/4] Saving results...")
results = {
    'patterns_class_0': patterns_class_0,
    'patterns_class_1': patterns_class_1,
    'all_patterns': list(all_patterns),
    'class_0_graphs': class_0_graphs,
    'class_1_graphs': class_1_graphs,
    'min_support': min_support,
    'time_class_0': time_class_0,
    'time_class_1': time_class_1
}

with open('gspan_patterns.pkl', 'wb') as f:
    pickle.dump(results, f)

print("    Results saved to 'gspan_patterns.pkl'")

# Summary
print("\n" + "="*60)
print("Summary:")
print(f"  Class 0 patterns: {len(patterns_class_0)}")
print(f"  Class 1 patterns: {len(patterns_class_1)}")
print(f"  Total unique patterns: {len(all_patterns)}")
print(f"  Total mining time: {time_class_0 + time_class_1:.2f} seconds")
print("="*60)
print("✅ Pattern mining complete!")
print("="*60)