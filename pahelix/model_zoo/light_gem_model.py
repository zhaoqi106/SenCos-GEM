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
This is an implementation of LiteGEM in PyTorch + PyG.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, GraphNorm

from pahelix.networks.compound_encoder import AtomEmbedding, AtomFloatEmbedding, BondEmbedding


def batch_norm_1d(num_channels):
    """tbd"""
    return nn.BatchNorm1d(num_channels)


def norm_layer(norm_type, nc):
    """tbd"""
    norm = norm_type.lower()
    if norm == 'batch':
        layer = batch_norm_1d(nc)
    elif norm == 'layer':
        layer = nn.LayerNorm(nc)
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm)
    return layer


def act_layer(act_type, inplace=False, neg_slope=0.2, n_prelu=1):
    """tbd"""
    act = act_type.lower()
    if act == 'relu':
        layer = nn.ReLU()
    elif act == 'leakyrelu':
        layer = nn.LeakyReLU(neg_slope, inplace)
    elif act == 'prelu':
        layer = nn.PReLU(num_parameters=n_prelu, init=neg_slope)
    elif act == 'swish':
        layer = nn.SiLU()  # PyTorch's swish equivalent
    else:
        raise NotImplementedError('activation layer [%s] is not found' % act)
    return layer


def Linear(input_size, hidden_size, with_bias=True):
    """tbd"""
    fc = nn.Linear(input_size, hidden_size, bias=with_bias)
    nn.init.xavier_uniform_(fc.weight)
    if with_bias:
        nn.init.zeros_(fc.bias)
    return fc


class MLP(nn.Module):
    """tbd"""
    def __init__(self, channels, act='swish', norm=None, bias=True, drop=0., last_lin=False):
        super().__init__()
        layers = []
        for i in range(1, len(channels)):
            layers.append(Linear(channels[i - 1], channels[i], bias))
            if (i == len(channels) - 1) and last_lin:
                continue
            if norm is not None and norm.lower() != 'none':
                layers.append(norm_layer(norm, channels[i]))
            if act is not None and act.lower() != 'none':
                layers.append(act_layer(act))
            if drop > 0:
                layers.append(nn.Dropout(drop))
        self.m = nn.Sequential(*layers)

    def forward(self, x):
        return self.m(x)


class LiteGEMConv(MessagePassing):
    """tbd"""
    def __init__(self, config, with_efeat=True):
        super().__init__(aggr='add')  # default PyG aggregation
        self.config = config
        self.with_efeat = with_efeat
        self.aggr_type = self.config["aggr"]
        self.learn_t = self.config["learn_t"]
        self.learn_p = self.config["learn_p"]
        self.init_t = self.config["init_t"]
        self.init_p = self.config["init_p"]
        self.eps = 1e-7
        self.emb_dim = self.config["emb_dim"]

        if self.with_efeat:
            self.bond_encoder = BondEmbedding(self.config["bond_names"], self.emb_dim)

        self.concat = config["concat"]
        if self.concat:
            self.fc_concat = Linear(self.emb_dim * 3, self.emb_dim)

        channels_list = [self.emb_dim]
        for i in range(1, self.config["mlp_layers"]):
            channels_list.append(self.emb_dim * 2)
        channels_list.append(self.emb_dim)
        self.mlp = MLP(channels_list, norm=self.config["norm"], last_lin=True)

        if self.learn_t and self.aggr_type == "softmax":
            self.t = nn.Parameter(torch.tensor(self.init_t, dtype=torch.float32))
        else:
            self.t = self.init_t

        if self.learn_p:
            self.p = nn.Parameter(torch.tensor(self.init_p, dtype=torch.float32))

    def forward(self, x, edge_index, edge_attr=None):
        """tbd"""
        if self.with_efeat and edge_attr is not None:
            e = self.bond_encoder(edge_attr)
        else:
            e = edge_attr

        if self.concat:
            h = torch.cat([x[edge_index[1]], x[edge_index[0]], e], dim=1)
            h = self.fc_concat(h)
        elif self.with_efeat:
            h = x[edge_index[0]] + e
        else:
            h = x[edge_index[0]]

        h = F.silu(h) + self.eps
        out = self.propagate(edge_index, x=h)

        out = x + out
        out = self.mlp(out)
        return out

    def message(self, x_j):
        if self.aggr_type == 'softmax':
            alpha = torch.softmax(x_j * self.t, dim=0)
            return x_j * alpha
        elif self.aggr_type == 'power':
            raise NotImplementedError
        else:
            return x_j


class LiteGEM(nn.Module):
    """tbd"""
    def __init__(self, config, with_efeat=True):
        super().__init__()
        self.config = config
        self.with_efeat = with_efeat
        self.num_layers = config["num_layers"]
        self.drop_ratio = config["dropout_rate"]
        self.virtual_node = config["virtual_node"]
        self.emb_dim = config["emb_dim"]
        self.norm = config["norm"]
        self.num_tasks = config["num_tasks"]

        self.atom_names = config["atom_names"]
        self.atom_float_names = config["atom_float_names"]
        self.bond_names = config["bond_names"]

        self.gnns = nn.ModuleList()
        self.norms = nn.ModuleList()

        if self.virtual_node:
            self.mlp_virtualnode_list = nn.ModuleList()
            self.virtualnode_embedding = nn.Parameter(torch.zeros(1, self.emb_dim))
            for layer in range(self.num_layers - 1):
                self.mlp_virtualnode_list.append(MLP([self.emb_dim]*3, norm=self.norm))

        for layer in range(self.num_layers):
            self.gnns.append(LiteGEMConv(config, with_efeat=not self.with_efeat))
            self.norms.append(norm_layer(self.norm, self.emb_dim))

        self.atom_embedding = AtomEmbedding(self.atom_names, self.emb_dim)
        self.atom_float_embedding = AtomFloatEmbedding(self.atom_float_names, self.emb_dim)

        if self.with_efeat:
            self.init_bond_embedding = BondEmbedding(self.config["bond_names"], self.emb_dim)

        self.pool = global_add_pool
        if not self.config["graphnorm"]:
            self.gn = GraphNorm()

        hidden_size = self.emb_dim
        if self.config["clf_layers"] == 3:
            self.graph_pred_linear = nn.Sequential(
                Linear(hidden_size, hidden_size // 2),
                batch_norm_1d(hidden_size // 2),
                nn.SiLU(),
                Linear(hidden_size // 2, hidden_size // 4),
                batch_norm_1d(hidden_size // 4),
                nn.SiLU(),
                Linear(hidden_size // 4, self.num_tasks)
            )
        elif self.config["clf_layers"] == 2:
            self.graph_pred_linear = nn.Sequential(
                Linear(hidden_size, hidden_size // 2),
                batch_norm_1d(hidden_size // 2),
                nn.SiLU(),
                Linear(hidden_size // 2, self.num_tasks)
            )
        else:
            self.graph_pred_linear = Linear(hidden_size, self.num_tasks)

    def forward(self, g):
        """tbd"""
        h = self.atom_embedding(g.x)
        h += self.atom_float_embedding(g.x)

        if self.virtual_node:
            virtualnode_embedding = self.virtualnode_embedding.expand(g.num_graph, -1)
            h = h + virtualnode_embedding[g.batch]

        if self.with_efeat:
            edge_emb = self.init_bond_embedding(g.edge_attr)
        else:
            edge_emb = g.edge_attr

        h = self.gnns[0](h, g.edge_index, edge_emb)
        if self.config["graphnorm"]:
            h = self.gn(h, g.batch)

        for layer in range(1, self.num_layers):
            h1 = self.norms[layer - 1](h)
            h2 = F.silu(h1)
            h2 = F.dropout(h2, p=self.drop_ratio, training=self.training)

            if self.virtual_node:
                virtualnode_embedding_temp = self.pool(h2, g.batch) + virtualnode_embedding
                virtualnode_embedding = self.mlp_virtualnode_list[layer - 1](virtualnode_embedding_temp)
                virtualnode_embedding = F.dropout(virtualnode_embedding, self.drop_ratio, training=self.training)
                h2 = h2 + virtualnode_embedding[g.batch]

            h = self.gnns[layer](h2, g.edge_index, edge_emb) + h
            if self.config["graphnorm"]:
                h = self.gn(h, g.batch)

        h = self.norms[self.num_layers - 1](h)
        h = F.dropout(h, p=self.drop_ratio, training=self.training)

        # Pool node features to get graph-level representation
        h_graph = self.pool(h, g.batch)
        # return graph, node, edge representation
        return h_graph, h, edge_emb

