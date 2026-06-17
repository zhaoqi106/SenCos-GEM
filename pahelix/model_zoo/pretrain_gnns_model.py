#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This is an implementation of pretrain gnns:
https://arxiv.org/abs/1905.12265
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool

from pahelix.networks.gnn_block import GIN
from pahelix.networks.compound_encoder import AtomEmbedding, BondEmbedding
from pahelix.utils.compound_tools import CompoundKit
from pahelix.networks.gnn_block import MeanPool, GraphNorm


class PretrainGNNModel(nn.Module):
    """
    The basic GNN Model used in pretrain gnns.

    Args:
        model_config(dict): a dict of model configurations.
    """
    def __init__(self, model_config={}):
        super(PretrainGNNModel, self).__init__()

        self.embed_dim = model_config.get('embed_dim', 300)
        self.dropout_rate = model_config.get('dropout_rate', 0.5)
        self.norm_type = model_config.get('norm_type', 'batch_norm')
        self.graph_norm = model_config.get('graph_norm', False)
        self.residual = model_config.get('residual', False)
        self.layer_num = model_config.get('layer_num', 5)
        self.gnn_type = model_config.get('gnn_type', 'gin')
        self.JK = model_config.get('JK', 'last')
        self.readout = model_config.get('readout', 'mean')

        self.atom_names = model_config['atom_names']
        self.bond_names = model_config['bond_names']

        self.atom_embedding = AtomEmbedding(self.atom_names, self.embed_dim)
        self.bond_embedding_list = nn.ModuleList()
        self.gnn_list = nn.ModuleList()
        self.norm_list = nn.ModuleList()
        self.graph_norm_list = nn.ModuleList()
        self.dropout_list = nn.ModuleList()

        for layer_id in range(self.layer_num):
            self.bond_embedding_list.append(BondEmbedding(self.bond_names, self.embed_dim))

            if self.gnn_type == 'gin':
                self.gnn_list.append(GIN(self.embed_dim))
            else:
                raise ValueError(self.gnn_type)

            if self.norm_type == 'batch_norm':
                self.norm_list.append(nn.BatchNorm1d(self.embed_dim))
            elif self.norm_type == 'layer_norm':
                self.norm_list.append(nn.LayerNorm(self.embed_dim))
            else:
                raise ValueError(self.norm_type)

            if self.graph_norm:
                self.graph_norm_list.append(GraphNorm())

            self.dropout_list.append(nn.Dropout(self.dropout_rate))

        # TODO: use self-implemented MeanPool due to pgl bug.
        if self.readout == 'mean':
            self.graph_pool = MeanPool()
        else:
            self.graph_pool = global_add_pool  # PyG sum pool

        print('[PretrainGNNModel] embed_dim:%s' % self.embed_dim)
        print('[PretrainGNNModel] dropout_rate:%s' % self.dropout_rate)
        print('[PretrainGNNModel] norm_type:%s' % self.norm_type)
        print('[PretrainGNNModel] graph_norm:%s' % self.graph_norm)
        print('[PretrainGNNModel] residual:%s' % self.residual)
        print('[PretrainGNNModel] layer_num:%s' % self.layer_num)
        print('[PretrainGNNModel] gnn_type:%s' % self.gnn_type)
        print('[PretrainGNNModel] JK:%s' % self.JK)
        print('[PretrainGNNModel] readout:%s' % self.readout)
        print('[PretrainGNNModel] atom_names:%s' % str(self.atom_names))
        print('[PretrainGNNModel] bond_names:%s' % str(self.bond_names))

    @property
    def node_dim(self):
        """the out dim of graph_repr"""
        return self.embed_dim

    @property
    def graph_dim(self):
        """the out dim of graph_repr"""
        return self.embed_dim

    def forward(self, data):
        """
        Build the network.
        """
        x = self.atom_embedding(data.x)  # node features
        node_feat_list = [x]

        for layer_id in range(self.layer_num):
            edge_feat = self.bond_embedding_list[layer_id](data.edge_attr)
            x = self.gnn_list[layer_id](data, node_feat_list[layer_id], edge_feat)
            x = self.norm_list[layer_id](x)
            if self.graph_norm:
                x = self.graph_norm_list[layer_id](data, x)
            if layer_id < self.layer_num - 1:
                x = F.relu(x)
            x = self.dropout_list[layer_id](x)
            if self.residual:
                x = x + node_feat_list[layer_id]
            node_feat_list.append(x)

        if self.JK == "sum":
            node_repr = torch.sum(torch.stack(node_feat_list, dim=0), dim=0)
        elif self.JK == "mean":
            node_repr = torch.mean(torch.stack(node_feat_list, dim=0), dim=0)
        elif self.JK == "last":
            node_repr = node_feat_list[-1]
        else:
            raise ValueError(self.JK)

        # graph-level representation
        if self.readout == 'mean':
            graph_repr = self.graph_pool(x, data.batch)
        else:
            graph_repr = global_add_pool(x, data.batch)

        return node_repr, graph_repr


class AttrmaskModel(nn.Module):
    """
    This is a pretraining model used by pretrain gnns for attribute mask training.

    Returns:
        loss: the loss variance of the model.
    """
    def __init__(self, model_config, compound_encoder):
        super(AttrmaskModel, self).__init__()
        self.compound_encoder = compound_encoder
        out_size = CompoundKit.get_atom_feature_size('atomic_num') + 3
        self.linear = nn.Linear(compound_encoder.node_dim, out_size)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, data, masked_node_indice, masked_node_labels):
        """
        Build the network.
        """
        node_repr, graph_repr = self.compound_encoder(data)
        masked_node_repr = node_repr[masked_node_indice]
        logits = self.linear(masked_node_repr)
        loss = self.criterion(logits, masked_node_labels)
        return loss


class SupervisedModel(nn.Module):
    """
    This is a pretraining model used by pretrain gnns for supervised training.

    Returns:
        self.loss: the loss variance of the model.
    """
    def __init__(self, model_config, compound_encoder):
        super(SupervisedModel, self).__init__()
        self.task_num = model_config['task_num']
        self.compound_encoder = compound_encoder
        self.linear = nn.Linear(compound_encoder.graph_dim, self.task_num)
        self.criterion = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, data, labels, valids):
        """
        Build the network.
        """
        node_repr, graph_repr = self.compound_encoder(data)
        logits = self.linear(graph_repr)
        loss = self.criterion(logits, labels)
        loss = torch.sum(loss * valids) / torch.sum(valids)
        return loss
