import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool
from torch_geometric.loader import DataLoader
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle
import time
import numpy as np
import matplotlib.pyplot as plt

print("="*60)
print("Q-2: Training GNN Models")
print("="*60)

# Load data
print("\n[1/6] Loading preprocessed data...")
with open('mutag_pyg_data.pkl', 'rb') as f:
    graphs = pickle.load(f)
print(f"    Loaded {len(graphs)} graphs")

# Split data
train_graphs, test_graphs = train_test_split(graphs, test_size=0.2, random_state=42)
print(f"    Train: {len(train_graphs)}, Test: {len(test_graphs)}")

train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

# Device
device = torch.device('cpu')  # Using CPU for this project

# ========== GCN Model ==========
print("\n[2/6] Defining GCN Model...")

class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3):
        super(GCN, self).__init__()
        self.num_layers = num_layers
        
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
        
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

# ========== GIN Model ==========
print("[3/6] Defining GIN Model...")

class GIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3):
        super(GIN, self).__init__()
        self.num_layers = num_layers
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # First layer
        mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(mlp))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Hidden layers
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
        
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

# Training function
def train_model(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

# Evaluation function
def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)
            pred = out.argmax(dim=1)
            prob = F.softmax(out, dim=1)[:, 1]
            
            y_true.extend(data.y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
            y_prob.extend(prob.cpu().numpy())
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'auc': roc_auc_score(y_true, y_prob)
    }
    return metrics

# ========== Train GCN ==========
print("\n[4/6] Training GCN Model...")

input_dim = graphs[0].x.shape[1]  # 7
hidden_dim = 64
output_dim = 2
num_epochs = 100

gcn_model = GCN(input_dim, hidden_dim, output_dim, num_layers=3).to(device)
gcn_optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.01)

gcn_train_losses = []
gcn_start_time = time.time()

for epoch in range(num_epochs):
    loss = train_model(gcn_model, train_loader, gcn_optimizer, device)
    gcn_train_losses.append(loss)
    
    if (epoch + 1) % 20 == 0:
        metrics = evaluate_model(gcn_model, test_loader, device)
        print(f"  Epoch {epoch+1}/{num_epochs}: Loss={loss:.4f}, Test Acc={metrics['accuracy']:.4f}")

gcn_train_time = time.time() - gcn_start_time

# Final evaluation
gcn_start_test = time.time()
gcn_metrics = evaluate_model(gcn_model, test_loader, device)
gcn_test_time = time.time() - gcn_start_test

print(f"\nGCN Results:")
print(f"  Accuracy: {gcn_metrics['accuracy']:.4f}")
print(f"  Precision: {gcn_metrics['precision']:.4f}")
print(f"  Recall: {gcn_metrics['recall']:.4f}")
print(f"  F1-Score: {gcn_metrics['f1']:.4f}")
print(f"  AUC-ROC: {gcn_metrics['auc']:.4f}")
print(f"  Training time: {gcn_train_time:.4f}s")
print(f"  Testing time: {gcn_test_time:.4f}s")

# ========== Train GIN ==========
print("\n[5/6] Training GIN Model...")

gin_model = GIN(input_dim, hidden_dim, output_dim, num_layers=3).to(device)
gin_optimizer = torch.optim.Adam(gin_model.parameters(), lr=0.01)

gin_train_losses = []
gin_start_time = time.time()

for epoch in range(num_epochs):
    loss = train_model(gin_model, train_loader, gin_optimizer, device)
    gin_train_losses.append(loss)
    
    if (epoch + 1) % 20 == 0:
        metrics = evaluate_model(gin_model, test_loader, device)
        print(f"  Epoch {epoch+1}/{num_epochs}: Loss={loss:.4f}, Test Acc={metrics['accuracy']:.4f}")

gin_train_time = time.time() - gin_start_time

# Final evaluation
gin_start_test = time.time()
gin_metrics = evaluate_model(gin_model, test_loader, device)
gin_test_time = time.time() - gin_start_test

print(f"\nGIN Results:")
print(f"  Accuracy: {gin_metrics['accuracy']:.4f}")
print(f"  Precision: {gin_metrics['precision']:.4f}")
print(f"  Recall: {gin_metrics['recall']:.4f}")
print(f"  F1-Score: {gin_metrics['f1']:.4f}")
print(f"  AUC-ROC: {gin_metrics['auc']:.4f}")
print(f"  Training time: {gin_train_time:.4f}s")
print(f"  Testing time: {gin_test_time:.4f}s")

# ========== Save Results ==========
print("\n[6/6] Saving results...")

results = {
    'gcn_model': gcn_model.state_dict(),
    'gin_model': gin_model.state_dict(),
    'gcn_metrics': gcn_metrics,
    'gin_metrics': gin_metrics,
    'gcn_train_time': gcn_train_time,
    'gin_train_time': gin_train_time,
    'gcn_test_time': gcn_test_time,
    'gin_test_time': gin_test_time,
    'gcn_losses': gcn_train_losses,
    'gin_losses': gin_train_losses
}

with open('q2_gnn_results.pkl', 'wb') as f:
    pickle.dump(results, f)

# Plot training curves
plt.figure(figsize=(10, 5))
plt.plot(gcn_train_losses, label='GCN', linewidth=2)
plt.plot(gin_train_losses, label='GIN', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.title('GNN Training Loss Curves')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('q2_training_curves.png', dpi=300, bbox_inches='tight')
print("  Saved: q2_training_curves.png")

# Summary
print("\n" + "="*60)
print("SUMMARY - Q-2 GNN Results:")
print("="*60)
print(f"\nGCN:")
print(f"  Acc: {gcn_metrics['accuracy']:.4f} | Prec: {gcn_metrics['precision']:.4f} | Rec: {gcn_metrics['recall']:.4f}")
print(f"  F1: {gcn_metrics['f1']:.4f} | AUC: {gcn_metrics['auc']:.4f}")
print(f"  Train: {gcn_train_time:.2f}s | Test: {gcn_test_time:.4f}s")

print(f"\nGIN:")
print(f"  Acc: {gin_metrics['accuracy']:.4f} | Prec: {gin_metrics['precision']:.4f} | Rec: {gin_metrics['recall']:.4f}")
print(f"  F1: {gin_metrics['f1']:.4f} | AUC: {gin_metrics['auc']:.4f}")
print(f"  Train: {gin_train_time:.2f}s | Test: {gin_test_time:.4f}s")
print("="*60)
print("✅ Q-2 GNN training complete!")
print("="*60)