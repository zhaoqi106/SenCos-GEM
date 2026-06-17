#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
| Blocks for Graph Neural Network (GNN)
| Adapted from https://github.com/snap-stanford/pretrain-gnns/blob/master/chem/model.py
"""

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool, MessagePassing


class GraphNorm(nn.Module):
    """Implementation of graph normalization. Each node features is divied by sqrt(num_nodes) per graphs.
    
    Args:
        graph: the graph object from (:code:`Graph`)
        feature: A tensor with shape (num_nodes, feature_size).

    Return:
        A tensor with shape (num_nodes, hidden_size)

    References:

    [1] BENCHMARKING GRAPH NEURAL NETWORKS. https://arxiv.org/abs/2003.00982

    """

    def __init__(self):
        super(GraphNorm, self).__init__()

    def forward(self, graph, feature):
        """graph norm"""
        # graph is expected to be a PyG Batch/Data with attribute `batch`
        device = feature.device
        ones = torch.ones((feature.size(0), 1), dtype=torch.float32, device=device)
        norm = global_add_pool(ones, graph.batch)  # (num_graphs, 1)
        norm = torch.sqrt(norm)  # sqrt(num_nodes) per graph
        norm = norm[graph.batch]  # broadcast to nodes
        return feature / norm


class MeanPool(nn.Module):
    """
    TODO: temporary class due to pgl mean pooling
    """
    def __init__(self):
        super().__init__()

    def forward(self, graph, node_feat):
        """
        mean pooling
        """
        device = node_feat.device
        sum_pooled = global_add_pool(node_feat, graph.batch)
        ones = torch.ones_like(node_feat, dtype=torch.float32, device=device)
        ones_sum_pooled = global_add_pool(ones, graph.batch)
        pooled = sum_pooled / ones_sum_pooled
        return pooled


class GIN(MessagePassing):
    """
    Implementation of Graph Isomorphism Network (GIN) layer with edge features
    """
    def __init__(
        self,
        hidden_size,
        *,
        use_edge_film: bool = False,
        edge_film_dropout: float = 0.0,
    ):
        super(GIN, self).__init__(aggr='add')  # aggregate function = sum
        self.use_edge_film = bool(use_edge_film)
        self.edge_film_dropout = float(edge_film_dropout)

        self.mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2),
                nn.ReLU(),
                nn.Linear(hidden_size * 2, hidden_size))

        if self.use_edge_film:
            # Edge-conditioned FiLM: edge_attr -> (gamma, beta), each with dim=hidden_size.
            # Message: m_{j->i} = gamma(edge) ⊙ x_j + beta(edge)
            # NOTE: user requested removing the MLP; keep a single linear projection.
            self.edge_film_dropout_layer = nn.Dropout(p=self.edge_film_dropout) if self.edge_film_dropout > 0 else nn.Identity()
            self.edge_film_proj = nn.Linear(hidden_size, hidden_size * 2)

    def forward(self, graph, node_feat, edge_feat):
        """
        Args:
            node_feat(tensor): node features with shape (num_nodes, feature_size).
            edge_feat(tensor): edges features with shape (num_edges, feature_size).
        """
        # graph is expected to provide edge_index (shape [2, num_edges])
        out = self.propagate(graph.edge_index, x=node_feat, edge_attr=edge_feat)
        out = self.mlp(out)
        return out

    def message(self, x_j, edge_attr):
        # x_j: neighbor node features
        # edge_attr: edge features aligned with edge_index
        if self.use_edge_film:
            edge_in = self.edge_film_dropout_layer(edge_attr)
            gamma_beta = self.edge_film_proj(edge_in)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            gamma = torch.sigmoid(gamma)
            return gamma * x_j + beta
        return x_j + edge_attr
