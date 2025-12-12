try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    
    import torch_geometric
    print(f"✅ PyTorch Geometric: {torch_geometric.__version__}")
    
    from torch_geometric.nn import GCNConv, global_mean_pool
    print("✅ GNN layers available!")
    
    print("\n🎉 Ready to build GNN models!")
    
except ImportError as e:
    print(f"❌ Missing: {e}")
    print("\nPlease run: pip install torch-geometric")