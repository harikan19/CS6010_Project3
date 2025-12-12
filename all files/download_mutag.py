from datasets import load_dataset

# Download MUTAG dataset
print("Downloading MUTAG dataset...")
dataset = load_dataset("graphs-datasets/MUTAG")

# Save it locally
dataset.save_to_disk("./MUTAG_data")

print("Dataset downloaded successfully!")
print(f"Number of graphs: {len(dataset['train'])}")

# Look at the first graph
print("\nFirst graph example:")
print(dataset['train'][0])