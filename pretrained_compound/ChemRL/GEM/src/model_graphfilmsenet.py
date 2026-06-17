#!/usr/bin/python
#-*-coding:utf-8-*-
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
gnn network
"""

import torch
import torch.nn as nn
from torch_scatter import scatter_mean

from pahelix.networks.basic_block import MLP
import torch.nn.functional as F 


class DownstreamModel(nn.Module):
    """
    Docstring for DownstreamModel,it is an supervised 
    GNN model which predicts the tasks shown in num_tasks and so on.
    """
    def __init__(self, model_config, compound_encoder):
        super(DownstreamModel, self).__init__()
        self.task_type = model_config['task_type']
        self.num_tasks = model_config['num_tasks']

        self.compound_encoder = compound_encoder
        self.norm = nn.LayerNorm(compound_encoder.graph_dim)
        head_dropout = float(model_config.get('dropout_rate', 0.0))
        self.mlp = MLP(
                model_config['layer_num'],
                in_size=compound_encoder.graph_dim,
                hidden_size=model_config['hidden_size'],
                out_size=self.num_tasks,
                act='leaky_relu',  # use LeakyReLU activation for prediction head
                dropout_rate=head_dropout)
        if self.task_type == 'class':
            self.out_act = nn.Sigmoid()

    def forward(self, atom_bond_graphs, bond_angle_graphs):
        """
        Define the forward function,set the parameter layer options.compound_encoder 
        creates a graph data holders that attributes and features in the graph.
        Returns:
            pred: the model prediction.
        """
        node_repr, edge_repr, graph_repr = self.compound_encoder(atom_bond_graphs, bond_angle_graphs)
        graph_repr = self.norm(graph_repr)
        pred = self.mlp(graph_repr)
        if self.task_type == 'class':
            pred = self.out_act(pred)
        return pred

class SEBlock(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(8, dim // reduction)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )

    def forward(self, graph_repr):
        # graph_repr: [B, D]
        g = graph_repr.mean(dim=0, keepdim=True) if graph_repr.dim() == 2 else graph_repr
        gate = self.fc(graph_repr) 
        return graph_repr * gate  # recalibrated


class PerDimFiLMBlock(nn.Module):
    def __init__(self, node_dim):
        super().__init__()
        self.gamma_proj = nn.Linear(node_dim, node_dim)
        self.beta_proj = nn.Linear(node_dim, node_dim)
        nn.init.xavier_uniform_(self.gamma_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.beta_proj.weight, gain=0.5)

    def forward(self, node_feat, agg):
        gamma = torch.sigmoid(self.gamma_proj(node_feat))
        beta = self.beta_proj(node_feat)
        return gamma * agg + beta


class DownstreamGraphFiLMSENETModel(nn.Module):
    def __init__(self, model_config, compound_encoder): 
        super().__init__()
        self.compound_encoder = compound_encoder
        self.task_type = model_config['task_type']
        self.num_tasks = model_config['num_tasks']
        # Optional auxiliary targets (high-dimensional descriptors) to reconstruct from graph_repr.
        # Example: {'morgan_fp': 200, 'maccs_fp': 167, 'daylight_fg_counts': 127}
        self.aux_target_dims = dict(model_config.get('aux_target_dims', {}) or {})
        
        embed_dim = compound_encoder.graph_dim
        se_reduction = model_config.get('se_reduction', 4) 

        self.norm = nn.LayerNorm(embed_dim)
        self.se = SEBlock(embed_dim, reduction=se_reduction)
        self.film = PerDimFiLMBlock(embed_dim)
        self.aux_heads = None
        if len(self.aux_target_dims) > 0:
            self.aux_heads = nn.ModuleDict({
                name: nn.Linear(embed_dim, int(dim)) for name, dim in self.aux_target_dims.items()
            })
        # Keep the downstream prediction head dropout aligned with the
        # configured dropout sweep unless explicitly overridden.
        head_dropout = float(model_config.get('head_dropout_rate', 0.0))
        self.mlp = MLP(
                model_config['layer_num'],
                in_size=embed_dim,
                hidden_size=model_config['hidden_size'],
                out_size=self.num_tasks,
                act='leaky_relu',  # prediction head activation
                dropout_rate=head_dropout)
        if self.task_type == 'class':
            self.out_act = nn.Sigmoid()

    def forward(self, atom_bond_graphs, bond_angle_graphs):
        _, edge_repr, graph_repr = self.compound_encoder(atom_bond_graphs, bond_angle_graphs)
        graph_repr = self.norm(graph_repr)
        graph_repr = self.se(graph_repr)
        edge_batch = atom_bond_graphs.batch[atom_bond_graphs.edge_index[0]]
        edge_repr_agg = scatter_mean(edge_repr, edge_batch, dim=0, dim_size=graph_repr.size(0))
        modulated_graph_repr = self.film(edge_repr_agg, graph_repr)

        if self.task_type == 'class':
            pred = self.out_act(self.mlp(modulated_graph_repr))
        else:
            pred = self.mlp(modulated_graph_repr)
        if self.aux_heads is not None:
            aux_out = {name: head(modulated_graph_repr) for name, head in self.aux_heads.items()}
            return pred, aux_out
        return pred
