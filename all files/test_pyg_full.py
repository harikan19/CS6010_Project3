import sys

print("Testing PyTorch and PyTorch Geometric installation...")
print("="*60)

try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
except ImportError:
    print("❌ PyTorch not installed")
    sys.exit(1)

try:
    import torch_geometric
    print(f"✅ PyTorch Geometric: {torch_geometric.__version__}")
except ImportError:
    print("❌ PyTorch Geometric not installed")
    print("   Run: pip install torch-geometric")
    sys.exit(1)

try:
    from torch_geometric.nn import GCNConv, GINConv, global_mean_pool
    print("✅ GCN and GIN layers available!")
except ImportError as e:
    print(f"❌ GNN layers not available: {e}")
    sys.exit(1)

print("="*60)
print("🎉 All requirements ready! You can build GNN models now!")
print("="*60)