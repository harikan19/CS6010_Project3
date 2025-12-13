# CS 6010 Project 3: Graph Classification on MUTAG Dataset

## Project Overview
Implementation of supervised machine learning approaches for graph classification 
using the MUTAG molecular dataset. Compares classic ML methods (Random Forest, SVM) 
with Graph Neural Networks (GCN, GIN).

## Dataset
MUTAG dataset: 188 molecular graphs (binary classification - mutagenic vs non-mutagenic)
- Source: https://huggingface.co/datasets/graphs-datasets/MUTAG
- Average: 18 nodes, 20 edges per graph
- Node features: 7-dimensional (atom types)
- Edge features: 4-dimensional (bond types)

## Requirements

Python 3.8+
torch==2.9.1
torch-geometric==2.7.0
scikit-learn
networkx
matplotlib
seaborn
pandas
numpy
datasets
pickle


Install dependencies:
bash
pip install torch torchvision
pip install torch-geometric
pip install scikit-learn networkx matplotlib seaborn pandas numpy datasets


## Project Structure

CS6010_Project3/
├── download_mutag.py          # Download and prepare MUTAG dataset
├── explore_data.py            # Dataset exploration and visualization
├── q1_gspan_mining.py         # Frequent subgraph mining
├── q1_train_models.py         # Train Random Forest and SVM
├── q1_ablation_studies.py     # Q-1 ablation studies
├── q2_prepare_data.py         # Convert data for GNNs
├── q2_train_gnns.py           # Train GCN and GIN models
├── q2_ablation_studies.py     # Q-2 ablation studies
├── q3_comparison.py           # Compare all approaches
├── q4_explainability.py       # Explainability analysis
└── README.md                  # This file


## Running the Code

### Step 1: Download Dataset
bash
python download_mutag.py


### Step 2: Explore Dataset
bash
python explore_data.py


### Step 3: Q-1 - Classic ML
bash
python q1_gspan_mining.py
python q1_train_models.py
python q1_ablation_studies.py


### Step 4: Q-2 - GNNs
bash
python q2_prepare_data.py
python q2_train_gnns.py
python q2_ablation_studies.py


### Step 5: Q-3 - Comparison
bash
python q3_comparison.py


### Step 6: Q-4 - Explainability
bash
python q4_explainability.py


## Results Summary

| Model | Accuracy | F1-Score | Training Time |
|-------|----------|----------|---------------|
| GIN | 0.9211 | 0.9455 | 10.96s |
| Random Forest | 0.8947 | 0.9200 | 0.19s |
| GCN | 0.8684 | 0.9057 | 11.03s |
| SVM | 0.8421 | 0.8846 | 0.01s |

## Key Findings
- GIN achieves best classification performance (92.11% accuracy)
- Classic ML is significantly faster (100x) than GNNs
- Random Forest provides best interpretability via feature importance
- GNNExplainer offers instance-specific explanations for GNN predictions

## Authors
[Your names and contributions]

## Date
December 2025
