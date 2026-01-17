# AI for Bio: Graph Neural Networks Lab

## Overview
This repository contains a study on the application of Graph Neural Networks (GNNs) to biological data analysis. The project focuses on classifying cancer subtypes (Luminal A vs. Luminal B) using gene expression profiles. It implements a Weighted Graph Convolutional Network (GCN) and compares its performance against a baseline Multi-Layer Perceptron (MLP) using both transductive and inductive learning approaches.

## Dataset
The project utilizes the `dataset_LUMINAL_A_B.csv` dataset, which consists of biological samples characterized by gene expression features.

* **Features:** Gene expression levels.
* **Classes:** Luminal A (0) and Luminal B (1).
* **Preprocessing:** Data is preprocessed using standard scaling (`StandardScaler`) followed by L2 normalization to ensure consistent feature contribution.

## Methodology

### Graph Construction
To apply GNNs to tabular gene expression data, a graph structure is inferred based on sample similarity:
* **Similarity Metric:** Pearson correlation coefficient between sample feature vectors.
* **Edge Creation:** A weighted graph is constructed using a k-Nearest Neighbors (k-NN) approach, connecting each node to its top $k=5$ most correlated neighbors. Self-loops are removed to prevent artificial reinforcement.

### Models
The repository implements and evaluates two primary neural network architectures:

1.  **Weighted Graph Convolutional Network (WeightedGCN):**
    * **Architecture:** Two `GCNConv` layers.
    * **Components:** Batch normalization, ReLU activation, and Dropout ($p=0.5$).
    * **Input:** Node features and the constructed weighted edge indices.

2.  **Multi-Layer Perceptron (MLP):**
    * **Purpose:** Serves as a non-geometric baseline to evaluate the benefit of structural graph information.
    * **Architecture:** Two linear layers mirroring the GCN structure (Linear -> BatchNorm -> ReLU -> Dropout -> Linear).

## Requirements
The project requires `Python3` and the following dependencies:

* `torch`
* `torch_geometric`
* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`

## Usage
The primary analysis is contained within the Jupyter Notebook `AI_for_Bio_GNN_Lab.ipynb`.

1.  **Mount Data:** Ensure the dataset `dataset_LUMINAL_A_B.csv` is accessible (the notebook assumes a Google Drive mount).
2.  **Run Pipeline:** Execute the notebook cells sequentially to:
    * Load and inspect the dataset.
    * Normalize features and encode labels.
    * Construct the correlation graph.
    * Train and evaluate the WeightedGCN.
    * Train and evaluate the baseline MLP.
3.  **Visualization:** The notebook includes t-SNE visualizations of the model embeddings to interpret class separation.

## Project Development and Results

Please reference the file [**REPORT.md**](/REPORT.md) to get further insights on *how the project was developed* and the *results achieved*.