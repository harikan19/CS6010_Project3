from datasets import load_from_disk
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
print("Loading MUTAG dataset...")
dataset = load_from_disk("./MUTAG_data")
train_data = dataset['train']

print(f"\n{'='*50}")
print(f"MUTAG Dataset Overview")
print(f"{'='*50}")
print(f"Total number of graphs: {len(train_data)}")

# Check class distribution
labels = [graph['y'][0] for graph in train_data]
unique, counts = np.unique(labels, return_counts=True)

print(f"\nClass Distribution:")
print(f"  Class 0 (Non-mutagenic): {counts[0]} graphs ({counts[0]/len(labels)*100:.1f}%)")
print(f"  Class 1 (Mutagenic): {counts[1]} graphs ({counts[1]/len(labels)*100:.1f}%)")

# Analyze graph sizes
num_nodes_list = [graph['num_nodes'] for graph in train_data]
num_edges_list = [len(graph['edge_index'][0]) for graph in train_data]

print(f"\nGraph Statistics:")
print(f"  Nodes per graph - Min: {min(num_nodes_list)}, Max: {max(num_nodes_list)}, Avg: {np.mean(num_nodes_list):.1f}")
print(f"  Edges per graph - Min: {min(num_edges_list)}, Max: {max(num_edges_list)}, Avg: {np.mean(num_edges_list):.1f}")

# Look at node features
sample_graph = train_data[0]
print(f"\nSample Graph Details (Graph 0):")
print(f"  Number of nodes: {sample_graph['num_nodes']}")
print(f"  Number of edges: {len(sample_graph['edge_index'][0])}")
print(f"  Node feature dimension: {len(sample_graph['node_feat'][0])}")
print(f"  Edge feature dimension: {len(sample_graph['edge_attr'][0])}")
print(f"  Label: {sample_graph['y'][0]} ({'Mutagenic' if sample_graph['y'][0] == 1 else 'Non-mutagenic'})")

# Create visualizations
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Class distribution
axes[0].bar(['Non-mutagenic (0)', 'Mutagenic (1)'], counts, color=['green', 'red'])
axes[0].set_ylabel('Number of Graphs')
axes[0].set_title('Class Distribution in MUTAG Dataset')
axes[0].set_ylim([0, max(counts) + 10])
for i, v in enumerate(counts):
    axes[0].text(i, v + 2, str(v), ha='center', fontweight='bold')

# Plot 2: Distribution of graph sizes
axes[1].hist(num_nodes_list, bins=20, color='blue', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Number of Nodes')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Distribution of Graph Sizes')

plt.tight_layout()
plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n✅ Visualization saved as 'dataset_analysis.png'")
plt.show()

print(f"\n{'='*50}")
print("Data exploration complete!")
print(f"{'='*50}")