#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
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
| Modified to be compatible with PGL
"""

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import scatter as scatter_sum


class GraphNorm(nn.Module):
    """Implementation of graph normalization. Each node features is divided by sqrt(num_nodes) per graphs.
    
    Args:
        graph: the graph object from (:code:`Data`) in PyG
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
        device = feature.device
        ones = torch.ones((feature.size(0), 1), dtype=torch.float32, device=device)
        norm = global_add_pool(ones, graph.batch)  # (num_graphs, 1)
        norm = torch.sqrt(norm)  # sqrt(num_nodes)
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


class GINConvEdge(nn.Module):
    """
    Implementation of Graph Isomorphism Network (GIN) layer with edge features
    """
    def __init__(self, hidden_size):
        super(GINConvEdge, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size)
        )

    def forward(self, edge_index: torch.Tensor, node_feat: torch.Tensor, edge_feat: torch.Tensor, batch: torch.Tensor):
        """
        Args:
            edge_index (tensor): Edge indices with shape (2, num_edges).
            node_feat (tensor): Node features with shape (num_nodes, feature_size).
            edge_feat (tensor): Edge features with shape (num_edges, feature_size).
            batch (tensor): Batch vector batch for each node in a graph.
        """
        num_nodes = node_feat.size(0)
        
        # src_feat + edge_feat
        src_nodes = edge_index[0]
        messages = node_feat[src_nodes] + edge_feat
        out = scatter_sum(messages, edge_index[1], dim=0, dim_size=num_nodes, reduce="sum")

        out = self.mlp(out)
        return out
