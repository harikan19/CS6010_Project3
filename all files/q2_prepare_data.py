from datasets import load_from_disk
import torch
from torch_geometric.data import Data
import pickle

print("="*60)
print("Q-2: Preparing MUTAG Data for GNNs")
print("="*60)

# Load dataset
print("\n[1/2] Loading MUTAG dataset...")
dataset = load_from_disk("./MUTAG_data")
train_data = dataset['train']
print(f"    Loaded {len(train_data)} graphs")

# Convert to PyTorch Geometric format
print("\n[2/2] Converting to PyTorch Geometric format...")

pyg_graphs = []

for idx, graph in enumerate(train_data):
    # Node features (7-dimensional one-hot encoded)
    x = torch.tensor(graph['node_feat'], dtype=torch.float)
    
    # Edge indices (2 x num_edges)
    edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)
    
    # Edge attributes (4-dimensional one-hot encoded)
    edge_attr = torch.tensor(graph['edge_attr'], dtype=torch.float)
    
    # Label
    y = torch.tensor([graph['y'][0]], dtype=torch.long)
    
    # Create PyG Data object
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    
    pyg_graphs.append(data)
    
    if (idx + 1) % 50 == 0:
        print(f"    Converted {idx + 1}/{len(train_data)} graphs...")

print(f"\n✅ Converted all {len(pyg_graphs)} graphs!")

# Save
print("\nSaving to file...")
with open('mutag_pyg_data.pkl', 'wb') as f:
    pickle.dump(pyg_graphs, f)

print("✅ Saved to 'mutag_pyg_data.pkl'")

# Show sample
print("\n" + "="*60)
print("Sample Graph:")
print("="*60)
sample = pyg_graphs[0]
print(f"Number of nodes: {sample.num_nodes}")
print(f"Number of edges: {sample.num_edges}")
print(f"Node feature dim: {sample.x.shape[1]}")
print(f"Edge feature dim: {sample.edge_attr.shape[1]}")
print(f"Label: {sample.y.item()}")
print("="*60)