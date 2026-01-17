# Report on Project Development and Results

## Transductive Approach

### Data analysis and Preprocessing

The first part of the Lab consisted in understanding the data. For this purpose I used `pandas`.

I examined:

- the shape of the dataset: [100, 1023]
- how many different datatypes there are: float64, int64
- the number of NaN values: 0
- the number of duplicate rows: 0

After I examined the data, I started with the preprocessing pipeline. At first, the only preprocessing I did was extracting the **labels** column and turning it into binary numeric values.

### Model Definition

I decided to implement a two layers GCN. The reason behind using only two layers is  to mitigate the well-known over-smoothing problem.
In deep GNN architectures, the recursive message-passing mechanism aggregates information from exponentially larger neighborhoods, this causes node representations to converge and become smooth (all very similar).
By limiting the network to two layers, we ensure that the model captures essential local structural information while preventing the node embeddings from becoming indistinguishable and losing their discriminative power.

Between the two GCN layers I inserted a batch and norm layer and a ReLU, and I applied a dropout coefficient of 0.5.

The optimizer I chose is the state of the art Adam and the loss criterion is Cross Entropy Loss.

```python
class myGCN(torch.nn.Module):
    def __init__(self, num_features, hidden_channels, num_classes):
        super().__init__()
        torch.manual_seed(12345)
        # two layers allow to prevent smoothing
        self.conv1 = GCNConv(num_features, hidden_channels)
        self.bn1 = torch.nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

model = WeightedGCN(num_features=1022, hidden_channels=16, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()
```

At this point I needed to convert my dataset to a graph structure that my model could understand and perform training.

---

**In the following paragraphs I will talk about the first approach that I tried to use, I will refer to this approach as the "Naive Approach". This Naive Approach did not yield good results, I will explain why.**

---

### Naive Approach Transductive: Creating graph Data structure

After I divided the dataset into ground truth and samples, I needed to turn everything into graph format.

I imported the `Data` class from the `torch_geometric.data` which implements the graph data format.

My first Idea was to compute the correlation between all samples and then use a threshold of correlation in order to create links only between nodes that have a correlation coefficient greater than the threshold.

Furthermore I decidet to start by not assigning a weight to the edge between two nodes but only using a binary logic: 1 if there is an edge and 0 if there is not an edge.

To compute correlation I used the numpy method `np.corrcoef` that is defined in the documentation like so:

```python
def corrcoef(x, y=None):
              ''' 
              Parameters:
              ----------
               x : array_like
                  A 1-D or 2-D array containing multiple variables and observations.
              y : array_like, optional
                  An additional set of variables and observations. `y` has the same
                  shape as `x`.
              Returns:
              ----------
              R : ndarray
                  The correlation coefficient matrix of the variables:

                  math:: R_{ij} = \\frac{ C_{ij} } { \\sqrt{ C_{ii} C_{jj} } }

                  Where C is the covariance matrix. The values of R belong to [-1, 1]
              '''
```

I then used the correlation matrix to create a list of edge indexes.

The next step was to partition the dataset into Train, Test, Validation. At this point I had to chose between using a **Transductive** or **Inductive** approach.

I decided to start with a **Transductive** approach because, since there are not many nodes in the graph, cutting the edges between the different train, test, validation sets could lead to not having enough information coming from the sourrounding nodes.

On the other hand, the drawback of using a transductive approach is that, since there are not many nodes in the graph, at training time the network could get enough information from the edges that connect training set and test set, in order to "cheat" during the test phase.

Since I did not need to cut the edges in this first step, I simply used the `train_test_split` method coming from `sklearn.model_selection`.

Then I created a function to generate a mask for each split in order to tell the Data structure how the dataset is partitioned.

### Naive Approach Transductive: Results

The results I got from this first experiment were quite disappointing.

The final accuracy I got oscillated between 0.4 and 0.5, and since there are only two ground truth classes this is the result you would expect from a random classifier.

The main problems in this initial approach were:

1. Using a correlation threshold makes the number of edges per node very variable because one node could have 0 edges and another node could have 100 edges. While this is not automatically a bad thing, having such a high variability in the number of edges could be not beneficial for the convergence of the model.
Furthermore, the correlation threshold should be tuned in order find the perfect value that fits this specific dataset.

2. The second problem is that I did not make a distinction between edges that were created by a high correlation and edges created by a correlation just above the threshold. In other words there was no distinction between strong edges and weak edges.

3. I realized I did not perform any form of scaling and normalization of my data.

---
**In the following paragraph I will talk about the improvements I made to the Naive approach and the final results that I got.**

---

### Improved Approach Transductive: Creating graph Data stucture

I decided to improve the Data structure by improving the preprocessing pipeline and modifying how the graph was built.

For what concerns the Preprocessing, I improved the pipeline by applying Scaling and Normalization beforehand. Scaling was applied to ensure that features with larger numerical scales do not disproportionately dominate the model's weight updates, what scaling does is mapping every individual value in between the range [-1, 1]. This was followed by row-wise normalization to ensure that node embeddings have a consistent magnitude, which stabilizes the gradient descent process, what normalization does is scaling all the values w.r.t. the total vector norm.

Together, these steps prevent numerical instability and ensure that the GCN focuses on the structural relationships within the graph rather than being biased by the raw magnitude of the input features.

For what concerns graph building, I decided to apply to substantial changes:

1. Instead of using a correlation threshold I used a Top-k approach, which means that for each node there are exactly *k* neighbors that are the top-k with the highest correlation. This guarantees that each single node has exactly k neighbors, which makes the graph more homogeneous and less subject to imbalances.

2. Instead of using a "on/off" approach for the edges, I decided to give each individual edge a weight, which is equal to its correlation value between the two nodes that it is connecting.

I changed the model in order to enable it to accept edge_weights as input in order to perform weighted message passing in the graph convolutional layers.

### Improved Approach Transductive: Model upgrade and results

```python
class WeightedGCN(torch.nn.Module):
    def __init__(self, num_features, hidden_channels, num_classes):
        super().__init__()
        torch.manual_seed(12345)
        # two layers allow to prevent smoothing
        self.conv1 = GCNConv(num_features, hidden_channels)
        self.bn1 = torch.nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)

    def forward(self, x, edge_index, edge_weight):
        x = self.conv1(x, edge_index, edge_weight)
        x = self.bn1(x)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return x
```

I performed 300 training epochs with this model and the results were much better compared to the initial attempt:

- The average validation accuracy is 0.6960
- The final validation accuracy (last epoch) is 0.65
- The best validation accuracy is 0.90

By using the t-Distributed Stochastic Neighbor Embedding dimensionality reduction method, we can visualize that the model was able to separate and cluster the two types of cancer successfully:

![plot](/transductive_plot.png)

---

**Although the results are valid, I want to compare them with a Inductive approach**

---

## Inductive Approach

### Creating graph Data structure

The difference between the transductive and the inductive approach is how we treat the train, test and validation sets.

We need to cut completely the edges that connect elements that live in different sets. For this purpose, I created a function that given a mask, leverages the `subgraph` method from `torch_geometric.utils` to cut the graph into two distinct subgraphs.

Since the number of nodes is limited to 100 and the number of links per nodes is 5 (guaranteed by the top-k mechanism) it is possible that a high number of links are lost while creating the inductive split. A possible solution could be to regenerate the edges after the split into three separate graphs, however this would mean changing the structure from the initial graph distribution.

```python
from torch_geometric.utils import subgraph

def create_inductive_graph(mask):
    new_edge_index, new_edge_attr = subgraph(
        mask,
        data.edge_index,
        edge_attr=data.edge_attr,
        relabel_nodes=True
    )

    return Data(
        x=data.x[mask],
        y=data.y[mask],
        edge_index=new_edge_index,
        edge_attr=new_edge_attr
    )

train_data = create_inductive_graph(data.train_mask)
val_data = create_inductive_graph(data.val_mask)
test_data = create_inductive_graph(data.test_mask)
```

### Results

I performed 300 training epochs with this approach. The average validation accuracy of the model was significantly higher during training, however the final validation accuracy and the best validation accuracy are really close to the ones of the transductive approach:

- The average validation accuracy is 0.7966
- The final validation accuracy (last epoch) is 0.60
- The best validation accuracy is 0.90

Again, by using the t-Distributed Stochastic Neighbor Embedding dimensionality reduction method, we can visualize that the model was able to separate and cluster the two tipes of cancer successfully, this time the separation appears to be more sharp:

![plot](/inductive_plot.png)

## Transductive vs Inductive comparison

So far in this laboratory, I tested two different learning paradigms: Transductive and Inductive. After analyzing the results, several key differences emerged regarding performance and model behavior.

### Information Flow

In the Transductive approach, the model has access to the entire graph structure during training. Even though the labels for the test set are hidden, the model can "see" the connections between training nodes and test nodes. This helps the model when the dataset is small (like my 100-node dataset) because it can use the features of the test nodes to better understand the overall distribution. However, as I noted before, this carries a risk where the model might "cheat" by learning specific patterns of the test nodes.

In the Inductive approach, the sets are completely separated. The training set is its own independent graph. This is a more fair test because the model has no knowledge of the test nodes features or their links during the training phase.

### Performance

Looking at the results, the Inductive approach showed a higher average validation accuracy (0.7966 compared to 0.6960 in the Transductive approach). This suggests that by forcing the model to learn from independent subgraphs, it may have developed more robust feature representations. This result could be explained by the fact that some connection that leaked from the test set into the training set might have actually acted as noise and make the model have more troubles in generalizing.

The t-SNE plots support this: the clusters in the Inductive approach appear sharper and better separated. However, both approaches reached the same "Best Validation Accuracy" of 0.90. This indicates that while the Inductive approach was more stable on average, both methods are capable of finding a high-quality solution for this specific dataset.

---

**The last step is comparing the GCN Transductive and Inductive approaches with an MLP**

---

## Multi Layer Perceptron

### Architecture

The primary difference lies in the information available to the model. The GCN utilizes the edges to aggregate information from neighboring nodes, effectively smoothing the features based on correlation. 

The MLP, however, treats every sample independently. It has no access to the edge_index or edge_weights, meaning it cannot benefit from the signals provided by the other nodes in the dataset.

The architecture itself mirrors the GCN model:

- Only two layers, this time instead of GCN layers we use linear layers.
- Batch and Norm in between layers
- ReLU non-linearity
- Dropout coefficient of 0.5

```python
class MLP(torch.nn.Module):
    def __init__(self, num_features, hidden_channels, num_classes):
        super().__init__()
        torch.manual_seed(12345)

        self.lin1 = Linear(num_features, hidden_channels)
        self.bn1 = torch.nn.BatchNorm1d(hidden_channels)

        self.lin2 = Linear(hidden_channels, num_classes)

    def forward(self, x):
        x = self.lin1(x)
        x = self.bn1(x)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin2(x)
        return x

mlp_model = MLP(num_features=1022, hidden_channels=16, num_classes=2)
mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()
```

### Results

I trained the MLP for 200 epochs. The perfomance was surprisingly similar to the GCN architecture:

- The average validation accuracy is 0.75
- The final validation accuracy (last epoch) is 0.65
- The best validation accuracy is 0.90

### Conclusions

The fact that the MLP achieved performance metrics nearly identical to the GCN approaches offers a crucial insight into the nature of this dataset and the problem definition.

One might expect the GCN to outperform the MLP significantly because it leverages relational data (the graph structure). However, we must consider how that graph structure was generated. Since the graph edges were constructed based on feature correlations, the "structural information" fed into the GCN is essentially a derivative of the node features themselves.

This implies two things:

1. High Feature Discriminability: The gene expression features alone possess strong discriminative power. The classes (Luminal A vs. Luminal B) are separable in the feature space without necessarily needing the smoothing effect of message passing.

2. Redundancy of Graph Structure: Because the graph is synthetic (inferred from data) rather than intrinsic (like a social network or chemical molecule), the GCN is essentially performing a weighted averaging of similar samples. The MLP, receiving the same raw features, was able to learn the decision boundaries just as effectively without this averaging step.

In conclusion:

This experiment demonstrates that for small datasets (100 nodes) where the graph topology is inferred from the features, increasing model complexity (adding graph convolutions) does not always guarantee a gain in predictive performance. The simple MLP was sufficient to capture the underlying biological signal.