import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.loader import DataLoader
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
import pickle
import time
import pandas as pd
import matplotlib.pyplot as plt

print("="*60)
print("Q-2: GNN Ablation Studies")
print("="*60)

# Load data
with open('mutag_pyg_data.pkl', 'rb') as f:
    graphs = pickle.load(f)

from sklearn.model_selection import train_test_split
train_graphs, test_graphs = train_test_split(graphs, test_size=0.2, random_state=42)

device = torch.device('cpu')

# Define models (same as before)
class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, pooling='mean'):
        super(GCN, self).__init__()
        self.num_layers = num_layers
        self.pooling = pooling
        
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        
        # Pooling
        if self.pooling == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling == 'sum':
            x = global_add_pool(x, batch)
        
        x = self.fc(x)
        return x

class GIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, pooling='mean'):
        super(GIN, self).__init__()
        self.num_layers = num_layers
        self.pooling = pooling
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(mlp))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        for _ in range(num_layers - 1):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
        
        if self.pooling == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling == 'sum':
            x = global_add_pool(x, batch)
        
        x = self.fc(x)
        return x

def train_and_evaluate(model, train_loader, test_loader, epochs=50, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = F.cross_entropy(out, data.y)
            loss.backward()
            optimizer.step()
    train_time = time.time() - start_time
    
    # Evaluate
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            out = model(data)
            pred = out.argmax(dim=1)
            y_true.extend(data.y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
    
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    return accuracy, f1, train_time

# ABLATION 1: Number of Layers
print("\n" + "="*60)
print("ABLATION 1: Impact of Number of Layers")
print("="*60)

layers_results = []
num_layers_list = [2, 3, 4, 5]
input_dim = 7
hidden_dim = 64
output_dim = 2

for num_layers in num_layers_list:
    print(f"\n[Testing {num_layers} layers]")
    
    # GCN
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    gcn = GCN(input_dim, hidden_dim, output_dim, num_layers=num_layers).to(device)
    gcn_acc, gcn_f1, gcn_time = train_and_evaluate(gcn, train_loader, test_loader, epochs=50)
    print(f"  GCN: Acc={gcn_acc:.4f}, F1={gcn_f1:.4f}, Time={gcn_time:.2f}s")
    
    # GIN
    gin = GIN(input_dim, hidden_dim, output_dim, num_layers=num_layers).to(device)
    gin_acc, gin_f1, gin_time = train_and_evaluate(gin, train_loader, test_loader, epochs=50)
    print(f"  GIN: Acc={gin_acc:.4f}, F1={gin_f1:.4f}, Time={gin_time:.2f}s")
    
    layers_results.append({
        'num_layers': num_layers,
        'gcn_acc': gcn_acc,
        'gcn_f1': gcn_f1,
        'gcn_time': gcn_time,
        'gin_acc': gin_acc,
        'gin_f1': gin_f1,
        'gin_time': gin_time
    })

# ABLATION 2: Hidden Dimensions
print("\n" + "="*60)
print("ABLATION 2: Impact of Hidden Dimensions")
print("="*60)

hidden_dim_results = []
hidden_dims = [32, 64, 128, 256]

for hd in hidden_dims:
    print(f"\n[Testing hidden_dim={hd}]")
    
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    # GCN
    gcn = GCN(input_dim, hd, output_dim, num_layers=3).to(device)
    gcn_acc, gcn_f1, gcn_time = train_and_evaluate(gcn, train_loader, test_loader, epochs=50)
    print(f"  GCN: Acc={gcn_acc:.4f}, F1={gcn_f1:.4f}, Time={gcn_time:.2f}s")
    
    # GIN
    gin = GIN(input_dim, hd, output_dim, num_layers=3).to(device)
    gin_acc, gin_f1, gin_time = train_and_evaluate(gin, train_loader, test_loader, epochs=50)
    print(f"  GIN: Acc={gin_acc:.4f}, F1={gin_f1:.4f}, Time={gin_time:.2f}s")
    
    hidden_dim_results.append({
        'hidden_dim': hd,
        'gcn_acc': gcn_acc,
        'gcn_f1': gcn_f1,
        'gcn_time': gcn_time,
        'gin_acc': gin_acc,
        'gin_f1': gin_f1,
        'gin_time': gin_time
    })

# ABLATION 3: Pooling Methods
print("\n" + "="*60)
print("ABLATION 3: Impact of Pooling Methods")
print("="*60)

pooling_results = []
pooling_methods = ['mean', 'max', 'sum']

for pool in pooling_methods:
    print(f"\n[Testing pooling={pool}]")
    
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    # GCN
    gcn = GCN(input_dim, 64, output_dim, num_layers=3, pooling=pool).to(device)
    gcn_acc, gcn_f1, gcn_time = train_and_evaluate(gcn, train_loader, test_loader, epochs=50)
    print(f"  GCN: Acc={gcn_acc:.4f}, F1={gcn_f1:.4f}, Time={gcn_time:.2f}s")
    
    # GIN
    gin = GIN(input_dim, 64, output_dim, num_layers=3, pooling=pool).to(device)
    gin_acc, gin_f1, gin_time = train_and_evaluate(gin, train_loader, test_loader, epochs=50)
    print(f"  GIN: Acc={gin_acc:.4f}, F1={gin_f1:.4f}, Time={gin_time:.2f}s")
    
    pooling_results.append({
        'pooling': pool,
        'gcn_acc': gcn_acc,
        'gcn_f1': gcn_f1,
        'gcn_time': gcn_time,
        'gin_acc': gin_acc,
        'gin_f1': gin_f1,
        'gin_time': gin_time
    })

# ABLATION 4: Learning Rates
print("\n" + "="*60)
print("ABLATION 4: Impact of Learning Rate")
print("="*60)

lr_results = []
learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:
    print(f"\n[Testing lr={lr}]")
    
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    
    # GCN
    gcn = GCN(input_dim, 64, output_dim, num_layers=3).to(device)
    gcn_acc, gcn_f1, gcn_time = train_and_evaluate(gcn, train_loader, test_loader, epochs=50, lr=lr)
    print(f"  GCN: Acc={gcn_acc:.4f}, F1={gcn_f1:.4f}, Time={gcn_time:.2f}s")
    
    # GIN
    gin = GIN(input_dim, 64, output_dim, num_layers=3).to(device)
    gin_acc, gin_f1, gin_time = train_and_evaluate(gin, train_loader, test_loader, epochs=50, lr=lr)
    print(f"  GIN: Acc={gin_acc:.4f}, F1={gin_f1:.4f}, Time={gin_time:.2f}s")
    
    lr_results.append({
        'learning_rate': lr,
        'gcn_acc': gcn_acc,
        'gcn_f1': gcn_f1,
        'gcn_time': gcn_time,
        'gin_acc': gin_acc,
        'gin_f1': gin_f1,
        'gin_time': gin_time
    })

# Save results
ablation_results = {
    'layers': layers_results,
    'hidden_dims': hidden_dim_results,
    'pooling': pooling_results,
    'learning_rates': lr_results
}

with open('q2_ablation_results.pkl', 'wb') as f:
    pickle.dump(ablation_results, f)

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Layers
df_layers = pd.DataFrame(layers_results)
axes[0, 0].plot(df_layers['num_layers'], df_layers['gcn_acc'], 'o-', label='GCN', linewidth=2, markersize=8)
axes[0, 0].plot(df_layers['num_layers'], df_layers['gin_acc'], 's-', label='GIN', linewidth=2, markersize=8)
axes[0, 0].set_xlabel('Number of Layers')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].set_title('Impact of Number of Layers')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Hidden Dimensions
df_hd = pd.DataFrame(hidden_dim_results)
axes[0, 1].plot(df_hd['hidden_dim'], df_hd['gcn_acc'], 'o-', label='GCN', linewidth=2, markersize=8)
axes[0, 1].plot(df_hd['hidden_dim'], df_hd['gin_acc'], 's-', label='GIN', linewidth=2, markersize=8)
axes[0, 1].set_xlabel('Hidden Dimension')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Impact of Hidden Dimensions')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Pooling
df_pool = pd.DataFrame(pooling_results)
x_pos = range(len(df_pool))
width = 0.35
axes[1, 0].bar([p - width/2 for p in x_pos], df_pool['gcn_acc'], width, label='GCN')
axes[1, 0].bar([p + width/2 for p in x_pos], df_pool['gin_acc'], width, label='GIN')
axes[1, 0].set_xlabel('Pooling Method')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Impact of Pooling Methods')
axes[1, 0].set_xticks(x_pos)
axes[1, 0].set_xticklabels(df_pool['pooling'])
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Plot 4: Learning Rate
df_lr = pd.DataFrame(lr_results)
axes[1, 1].semilogx(df_lr['learning_rate'], df_lr['gcn_acc'], 'o-', label='GCN', linewidth=2, markersize=8)
axes[1, 1].semilogx(df_lr['learning_rate'], df_lr['gin_acc'], 's-', label='GIN', linewidth=2, markersize=8)
axes[1, 1].set_xlabel('Learning Rate')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Impact of Learning Rate')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('q2_ablation_plots.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: q2_ablation_plots.png")

# Summary tables
print("\n" + "="*60)
print("ABLATION STUDY SUMMARY")
print("="*60)

print("\n1. Number of Layers:")
print(pd.DataFrame(layers_results).to_string(index=False))

print("\n2. Hidden Dimensions:")
print(pd.DataFrame(hidden_dim_results).to_string(index=False))

print("\n3. Pooling Methods:")
print(pd.DataFrame(pooling_results).to_string(index=False))

print("\n4. Learning Rates:")
print(pd.DataFrame(lr_results).to_string(index=False))

print("\n" + "="*60)
print("✅ Q-2 GNN Ablation Studies Complete!")
print("="*60)