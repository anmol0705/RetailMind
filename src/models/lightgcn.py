import torch
import torch.nn as nn
from torch_geometric.nn import LGConv


class LightGCN(nn.Module):
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
    He et al., SIGIR 2020 — used in production at Alibaba.

    Key insight: remove feature transformation and nonlinear activation from GCN.
    What remains is pure neighbourhood aggregation — simple, fast, effective.

    Layer update:  e^(k+1) = D^(-1/2) A D^(-1/2) e^(k)
    Final embed:   e_final  = mean(e^0, e^1, ..., e^K)
    Score:         score(u,i) = e_u · e_i  (dot product)
    """

    def __init__(self, num_nodes: int, embedding_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.num_nodes     = num_nodes
        self.embedding_dim = embedding_dim
        self.num_layers    = num_layers

        # One embedding table for ALL nodes (customers and products share the space)
        # Customer u → row u,  Product p → row (n_customers + p_local_idx)
        self.embedding = nn.Embedding(num_nodes, embedding_dim)

        # LGConv implements exactly the LightGCN graph conv (no weights, no bias)
        self.convs = nn.ModuleList([LGConv() for _ in range(num_layers)])

        nn.init.xavier_normal_(self.embedding.weight)

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Run K rounds of neighbourhood aggregation and return mean-pooled embeddings.
        Args:
            edge_index: [2, num_edges] — undirected graph (both directions present)
        Returns:
            [num_nodes, embedding_dim]
        """
        x = self.embedding.weight        # layer-0: raw learned embeddings
        layers = [x]

        for conv in self.convs:
            x = conv(x, edge_index)      # one hop of normalised neighbourhood avg
            layers.append(x)

        # Mean across layers captures multi-hop signals simultaneously
        return torch.stack(layers, dim=1).mean(dim=1)

    def predict(self, user_indices: torch.Tensor, item_indices: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        """Dot-product score for a batch of (user, item) pairs."""
        emb = self.forward(edge_index)
        return (emb[user_indices] * emb[item_indices]).sum(dim=1)

    def recommend(self, user_idx: int, edge_index: torch.Tensor,
                  all_item_indices: torch.Tensor, top_k: int = 10) -> torch.Tensor:
        """Top-K product node indices for one customer."""
        with torch.no_grad():
            emb    = self.forward(edge_index)
            scores = (emb[all_item_indices] * emb[user_idx]).sum(dim=1)
            return all_item_indices[scores.topk(top_k).indices]