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
This is an implementation of GeoGNN:
"""
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch_geometric.nn import global_mean_pool, MessagePassing

from pahelix.networks.gnn_block import GIN
from pahelix.networks.compound_encoder import AtomEmbedding, BondEmbedding, \
        BondFloatRBF, BondAngleFloatRBF
from pahelix.utils.compound_tools import CompoundKit
from pahelix.networks.gnn_block import MeanPool, GraphNorm
from pahelix.networks.basic_block import MLP


class DynamicMTLossBalancer:
    """
    Dynamic multi-task loss re-weighting (ported from SCAGE's calc_mt_loss).

    Given per-task losses L_i, compute a weighted/normalized combination:
    - normalize by running initial loss scale
    - compute dynamic weights w_i from recent loss ratio trends

    Notes:
    - Internal statistics are updated using detached loss values (optionally
      averaged across DDP ranks), while the returned combined loss keeps
      gradients w.r.t. the original losses.
    """

    def __init__(self, batch_considered: int = 200):
        self.batch_considered = int(batch_considered)
        self._loss_num = None
        self._device = None
        self.loss_init = None
        self.loss_last = None
        self.loss_last2 = None
        self.cur_step = 0

    def _ensure_state(self, loss_num: int, device: torch.device):
        loss_num = int(loss_num)
        if (
            self.loss_init is None
            or self._loss_num != loss_num
            or self._device is None
            or self._device != device
        ):
            self._loss_num = loss_num
            self._device = device
            self.loss_init = torch.zeros(loss_num, self.batch_considered, device=device)
            self.loss_last = torch.zeros(loss_num, max(1, self.batch_considered // 10), device=device)
            self.loss_last2 = torch.zeros(loss_num, max(1, self.batch_considered // 10), device=device)
            self.cur_step = 0

    @staticmethod
    def _ddp_mean(x: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            y = x.clone()
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
            y = y / float(dist.get_world_size())
            return y
        return x

    def combine(self, losses: torch.Tensor) -> torch.Tensor:
        """
        Args:
            losses: Tensor of shape [num_tasks], requires grad.
        Returns:
            combined scalar loss (requires grad).
        """
        if losses.dim() != 1:
            raise ValueError(f"losses must be 1D [num_tasks], got shape={tuple(losses.shape)}")
        loss_num = int(losses.shape[0])
        device = losses.device
        self._ensure_state(loss_num, device)

        # Use detached mean losses for statistics (to keep DDP ranks consistent).
        with torch.no_grad():
            loss_stats = self._ddp_mean(losses.detach())

        # Mirror SCAGE's calc_mt_loss update/compute schedule.
        if self.cur_step == 0:
            with torch.no_grad():
                self.loss_init[:, 0] = loss_stats
                self.loss_last2[:, 0] = loss_stats
                self.cur_step += 1
            denom = self.loss_init[:, 0].detach()
            return (losses / denom).mean()

        if self.cur_step == 1:
            with torch.no_grad():
                self.loss_last[:, 0] = loss_stats
                self.loss_init[:, 1] = loss_stats
                self.cur_step += 1
            denom = self.loss_init[:, :2].mean(dim=-1).detach()
            return (losses / denom).mean()

        # cur_step >= 2
        with torch.no_grad():
            # Note: slicing past dim is safe (PyTorch clamps to max dim).
            cur_loss_init = self.loss_init[:, : self.cur_step].mean(dim=-1)
            cur_loss_last = self.loss_last[:, : self.cur_step - 1].mean(dim=-1)
            cur_loss_last2 = self.loss_last2[:, : self.cur_step - 1].mean(dim=-1)
            w = torch.softmax(cur_loss_last / cur_loss_last2, dim=-1).detach()

            cur_init_idx = int(self.cur_step % self.batch_considered)
            self.loss_init[:, cur_init_idx] = loss_stats

            last_buf_len = self.loss_last.shape[1]
            cur_loss_last_step = int((self.cur_step - 1) % last_buf_len)
            self.loss_last2[:, cur_loss_last_step] = self.loss_last[:, cur_loss_last_step - 1]
            self.loss_last[:, cur_loss_last_step] = loss_stats
            self.cur_step += 1

        denom = cur_loss_init.detach()
        return (losses / denom * w).sum()


class GraphSEBlock(nn.Module):
    """
    Squeeze-and-Excitation over node features, pooled per-graph then broadcasted back to nodes.
    Placement: after message passing update, before residual addition.
    """
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        reduction = int(reduction)
        hidden = max(8, dim // max(1, reduction))
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.fc[2].weight)
        nn.init.zeros_(self.fc[2].bias)

    def forward(self, graph, node_feat):
        # node_feat: (N, D), graph.batch: (N,)
        g = global_mean_pool(node_feat, graph.batch)  # (B, D)
        gate = 2.0 * self.fc(g)
        return node_feat * gate[graph.batch]


class GeoGNNBlock(nn.Module):
    """
    GeoGNN Block
    """
    def __init__(
        self,
        embed_dim,
        dropout_rate,
        last_act,
        *,
        use_edge_film: bool = False,
        edge_film_dropout: float = 0.0,
        use_layer_se: bool = False,
        se_reduction: int = 4,
    ):
        super(GeoGNNBlock, self).__init__()

        self.embed_dim = embed_dim
        self.last_act = last_act

        self.gnn = GIN(
            embed_dim,
            use_edge_film=use_edge_film,
            edge_film_dropout=edge_film_dropout,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.graph_norm = GraphNorm()
        self.se = GraphSEBlock(embed_dim, reduction=se_reduction) if bool(use_layer_se) else None
        if last_act:
            self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
    
    def forward(self, graph, node_hidden, edge_hidden):
        """tbd"""
        out = self.gnn(graph, node_hidden, edge_hidden)
        out = self.norm(out)
        out = self.graph_norm(graph, out)
        if self.last_act:
            out = self.act(out)
        out = self.dropout(out)
        # Per-layer SE: after message passing update, before residual.
        if self.se is not None:
            out = self.se(graph, out)
        out = out + node_hidden
        return out


class GeoGNNModel(nn.Module):
    """
    The GeoGNN Model used in GEM.

    Args:
        model_config(dict): a dict of model configurations.
    """
    def __init__(self, model_config={}):
        super(GeoGNNModel, self).__init__()

        self.embed_dim = model_config.get('embed_dim', 32)
        self.dropout_rate = model_config.get('dropout_rate', 0.2)
        self.layer_num = model_config.get('layer_num', 8)
        self.readout = model_config.get('readout', 'mean')
        # Geometry-driven Edge-FiLM (optional):
        # Use edge features to generate (gamma, beta) to modulate neighbor messages.
        self.use_edge_film = bool(model_config.get('use_edge_film', False))
        self.edge_film_dropout = float(model_config.get('edge_film_dropout', 0.0))
        # Per-layer SE (optional)
        self.use_layer_se = bool(model_config.get('use_layer_se', False))
        self.se_reduction = int(model_config.get('se_reduction', 4))

        self.atom_names = model_config['atom_names']
        self.bond_names = model_config['bond_names']
        self.bond_float_names = model_config['bond_float_names']
        self.bond_angle_float_names = model_config['bond_angle_float_names']

        self.init_atom_embedding = AtomEmbedding(self.atom_names, self.embed_dim)
        self.init_bond_embedding = BondEmbedding(self.bond_names, self.embed_dim)
        self.init_bond_float_rbf = BondFloatRBF(self.bond_float_names, self.embed_dim)
        
        self.bond_embedding_list = nn.ModuleList()
        self.bond_float_rbf_list = nn.ModuleList()
        self.bond_angle_float_rbf_list = nn.ModuleList()
        self.atom_bond_block_list = nn.ModuleList()
        self.bond_angle_block_list = nn.ModuleList()
        for layer_id in range(self.layer_num):
            self.bond_embedding_list.append(
                    BondEmbedding(self.bond_names, self.embed_dim))
            self.bond_float_rbf_list.append(
                    BondFloatRBF(self.bond_float_names, self.embed_dim))
            self.bond_angle_float_rbf_list.append(
                    BondAngleFloatRBF(self.bond_angle_float_names, self.embed_dim))
            self.atom_bond_block_list.append(
                    GeoGNNBlock(
                        self.embed_dim,
                        self.dropout_rate,
                        last_act=(layer_id != self.layer_num - 1),
                        use_edge_film=self.use_edge_film,
                        edge_film_dropout=self.edge_film_dropout,
                        use_layer_se=self.use_layer_se,
                        se_reduction=self.se_reduction,
                    ))
            self.bond_angle_block_list.append(
                    GeoGNNBlock(
                        self.embed_dim,
                        self.dropout_rate,
                        last_act=(layer_id != self.layer_num - 1),
                        # Keep original behavior for bond-angle graph by default.
                        use_edge_film=bool(model_config.get('use_bond_angle_edge_film', False)),
                        edge_film_dropout=self.edge_film_dropout,
                        use_layer_se=self.use_layer_se,
                        se_reduction=self.se_reduction,
                    ))
        
        # TODO: use self-implemented MeanPool due to pgl bug.
        if self.readout == 'mean':
            self.graph_pool = MeanPool()
        else:
            self.graph_pool = global_mean_pool  # fallback for PyG

        print('[GeoGNNModel] embed_dim:%s' % self.embed_dim)
        print('[GeoGNNModel] dropout_rate:%s' % self.dropout_rate)
        print('[GeoGNNModel] layer_num:%s' % self.layer_num)
        print('[GeoGNNModel] readout:%s' % self.readout)
        print('[GeoGNNModel] use_edge_film:%s' % self.use_edge_film)
        print('[GeoGNNModel] edge_film_dropout:%s' % self.edge_film_dropout)
        print('[GeoGNNModel] use_layer_se:%s' % self.use_layer_se)
        print('[GeoGNNModel] se_reduction:%s' % self.se_reduction)
        print('[GeoGNNModel] atom_names:%s' % str(self.atom_names))
        print('[GeoGNNModel] bond_names:%s' % str(self.bond_names))
        print('[GeoGNNModel] bond_float_names:%s' % str(self.bond_float_names))
        print('[GeoGNNModel] bond_angle_float_names:%s' % str(self.bond_angle_float_names))

    @property
    def node_dim(self):
        """the out dim of graph_repr"""
        return self.embed_dim

    @property
    def graph_dim(self):
        """the out dim of graph_repr"""
        return self.embed_dim

    def forward(self, atom_bond_graph, bond_angle_graph):
        """
        Build the network.
        """
        node_hidden = self.init_atom_embedding(atom_bond_graph.x)
        bond_embed = self.init_bond_embedding(atom_bond_graph.edge_attr)
        edge_hidden = bond_embed + self.init_bond_float_rbf(atom_bond_graph.bond_float_features)

        node_hidden_list = [node_hidden]
        edge_hidden_list = [edge_hidden]
        for layer_id in range(self.layer_num):
            node_hidden = self.atom_bond_block_list[layer_id](
                    atom_bond_graph,
                    node_hidden_list[layer_id],
                    edge_hidden_list[layer_id])
            
            cur_edge_hidden = self.bond_embedding_list[layer_id](atom_bond_graph.edge_attr)
            cur_edge_hidden = cur_edge_hidden + self.bond_float_rbf_list[layer_id](atom_bond_graph.bond_float_features)
            cur_angle_hidden = self.bond_angle_float_rbf_list[layer_id](bond_angle_graph.bond_angle_float_features)
            edge_hidden = self.bond_angle_block_list[layer_id](
                    bond_angle_graph,
                    cur_edge_hidden,
                    cur_angle_hidden)
            node_hidden_list.append(node_hidden)
            edge_hidden_list.append(edge_hidden)
        
        node_repr = node_hidden_list[-1]
        edge_repr = edge_hidden_list[-1]
        graph_repr = self.graph_pool(atom_bond_graph, node_repr)
        return node_repr, edge_repr, graph_repr


class GeoPredModel(nn.Module):
    """tbd"""
    def __init__(self, model_config, compound_encoder):
        super(GeoPredModel, self).__init__()
        self.compound_encoder = compound_encoder
        
        self.hidden_size = model_config['hidden_size']
        self.dropout_rate = model_config['dropout_rate']
        self.act = model_config['act']
        self.pretrain_tasks = model_config['pretrain_tasks']
        self.dynamic_mt_loss = bool(model_config.get("dynamic_mt_loss", False))
        self.dynamic_mt_batch_considered = int(model_config.get("dynamic_mt_batch_considered", 200))
        self._mt_balancer = (
            DynamicMTLossBalancer(batch_considered=self.dynamic_mt_batch_considered)
            if self.dynamic_mt_loss and len(self.pretrain_tasks) > 1
            else None
        )
        # Geometry consistency (Law of Cosines) between Blr/Bar/Adc heads.
        self.geo_consistency_weight = float(model_config.get("geo_consistency_weight", 0.0))
        self.geo_consistency_weight_base = float(self.geo_consistency_weight)
        # Cm is numerically much larger than the regression/BCE heads, so keep
        # a separate scalar to avoid overpowering the other pretraining tasks.
        self.cm_loss_weight = max(0.0, float(model_config.get("cm_loss_weight", 1.0)))
        
        # context mask
        if 'Cm' in self.pretrain_tasks:
            self.Cm_vocab = model_config['Cm_vocab']
            self.Cm_linear = nn.Linear(compound_encoder.embed_dim, self.Cm_vocab + 3)
            self.Cm_loss = nn.CrossEntropyLoss()
        # functinal group
        self.Fg_linear = nn.Linear(compound_encoder.embed_dim, model_config['Fg_size']) # 494
        self.Fg_loss = nn.BCEWithLogitsLoss()
        # bond angle with regression
        if 'Bar' in self.pretrain_tasks:
            self.Bar_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    act=self.act,
                    in_size=compound_encoder.embed_dim * 3,
                    out_size=1,
                    dropout_rate=self.dropout_rate)
            self.Bar_loss = nn.SmoothL1Loss()
        # bond length with regression
        if 'Blr' in self.pretrain_tasks:
            self.Blr_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    act=self.act,
                    in_size=compound_encoder.embed_dim * 2,
                    out_size=1,
                    dropout_rate=self.dropout_rate)
            self.Blr_loss = nn.SmoothL1Loss()
        # atom distance with classification
        if 'Adc' in self.pretrain_tasks:
            self.Adc_vocab = model_config['Adc_vocab']
            self.Adc_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    in_size=self.compound_encoder.embed_dim * 2,
                    act=self.act,
                    out_size=self.Adc_vocab + 3,
                    dropout_rate=self.dropout_rate)
            self.Adc_loss = nn.CrossEntropyLoss()
            # Bin centers for expected distance (0..20, inclusive).
            adc_centers = torch.linspace(0.0, 20.0, steps=self.Adc_vocab + 1)
            self.register_buffer("_adc_bin_centers", adc_centers)

        print('[GeoPredModel] pretrain_tasks:%s' % str(self.pretrain_tasks))
        print('[GeoPredModel] dynamic_mt_loss:%s' % str(self.dynamic_mt_loss))
        print('[GeoPredModel] geo_consistency_weight:%s' % str(self.geo_consistency_weight))
        print('[GeoPredModel] cm_loss_weight:%s' % str(self.cm_loss_weight))

    def set_geo_consistency_weight(self, weight: float):
        """Update geometry consistency weight (for warmup scheduling)."""
        try:
            w = float(weight)
        except Exception:
            w = 0.0
        self.geo_consistency_weight = max(0.0, w)

    def _get_Cm_loss(self, feed_dict, node_repr):
        masked_node_repr = torch.index_select(node_repr, 0, feed_dict['Cm_node_i'])
        logits = self.Cm_linear(masked_node_repr)
        loss = self.Cm_loss(logits, feed_dict['Cm_context_id'])
        return loss

    def _get_Fg_loss(self, feed_dict, graph_repr):
        fg_label = torch.cat(
                [feed_dict['Fg_morgan'], 
                feed_dict['Fg_daylight'], 
                feed_dict['Fg_maccs']], 1)
        logits = self.Fg_linear(graph_repr)
        loss = self.Fg_loss(logits, fg_label)
        return loss

    def _get_Bar_loss(self, feed_dict, node_repr):
        node_i_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_i'])
        node_j_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_j'])
        node_k_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_k'])
        node_ijk_repr = torch.cat([node_i_repr, node_j_repr, node_k_repr], dim=1)
        pred = self.Bar_mlp(node_ijk_repr)
        loss = self.Bar_loss(pred, feed_dict['Ba_bond_angle'] / np.pi)
        return loss

    def _get_Blr_loss(self, feed_dict, node_repr):
        node_i_repr = torch.index_select(node_repr, 0, feed_dict['Bl_node_i'])
        node_j_repr = torch.index_select(node_repr, 0, feed_dict['Bl_node_j'])
        node_ij_repr = torch.cat([node_i_repr, node_j_repr], dim=1)
        pred = self.Blr_mlp(node_ij_repr)
        loss = self.Blr_loss(pred, feed_dict['Bl_bond_length'])
        return loss

    def _get_Adc_loss(self, feed_dict, node_repr):
        node_i_repr = torch.index_select(node_repr, 0, feed_dict['Ad_node_i'])
        node_j_repr = torch.index_select(node_repr, 0, feed_dict['Ad_node_j'])
        node_ij_repr = torch.cat([node_i_repr, node_j_repr], dim=1)
        logits = self.Adc_mlp(node_ij_repr)
        atom_dist = torch.clamp(feed_dict['Ad_atom_dist'], 0.0, 20.0)
        atom_dist_id = (atom_dist / 20.0 * self.Adc_vocab).long()
        loss = self.Adc_loss(logits, atom_dist_id)
        return loss

    def _adc_logits_to_dist(self, logits):
        """
        Convert Adc logits to expected distance (in Angstrom).
        Use only the first Adc_vocab + 1 bins to match label encoding.
        """
        logits = logits[:, : self.Adc_vocab + 1]
        probs = F.softmax(logits, dim=-1)
        centers = self._adc_bin_centers.to(dtype=logits.dtype)
        return torch.sum(probs * centers, dim=-1)

    def _get_geo_consistency_loss(self, feed_dict, node_repr):
        """
        Enforce Law of Cosines consistency between Blr/Bar/Adc predictions.
        """
        if feed_dict['Ba_node_i'].numel() == 0:
            return torch.zeros([], device=node_repr.device, dtype=node_repr.dtype)

        node_i_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_i'])
        node_j_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_j'])
        node_k_repr = torch.index_select(node_repr, 0, feed_dict['Ba_node_k'])

        # Predicted bond lengths
        pred_l_ij = self.Blr_mlp(torch.cat([node_i_repr, node_j_repr], dim=1)).squeeze(-1)
        pred_l_jk = self.Blr_mlp(torch.cat([node_j_repr, node_k_repr], dim=1)).squeeze(-1)

        # Predicted bond angle (normalized in training target by / pi)
        pred_theta = self.Bar_mlp(torch.cat([node_i_repr, node_j_repr, node_k_repr], dim=1)).squeeze(-1)
        pred_theta = pred_theta * np.pi

        # Predicted distance between i and k (expected value from Adc logits)
        logits_ik = self.Adc_mlp(torch.cat([node_i_repr, node_k_repr], dim=1))
        pred_d_ik = self._adc_logits_to_dist(logits_ik)

        cos_term = pred_l_ij ** 2 + pred_l_jk ** 2 - 2.0 * pred_l_ij * pred_l_jk * torch.cos(pred_theta)
        loss = (pred_d_ik ** 2 - cos_term) ** 2
        return loss.mean()

    def forward(self, graph_dict, feed_dict, return_subloss=False):
        """
        Build the network.
        """
        node_repr, edge_repr, graph_repr = self.compound_encoder.forward(
                graph_dict['atom_bond_graph'], graph_dict['bond_angle_graph'])
        masked_node_repr, masked_edge_repr, masked_graph_repr = self.compound_encoder.forward(
                graph_dict['masked_atom_bond_graph'], graph_dict['masked_bond_angle_graph'])

        sub_losses = {}
        if 'Cm' in self.pretrain_tasks:
            sub_losses['Cm_loss'] = self._get_Cm_loss(feed_dict, node_repr)
            sub_losses['Cm_loss'] += self._get_Cm_loss(feed_dict, masked_node_repr)
        if 'Fg' in self.pretrain_tasks:
            sub_losses['Fg_loss'] = self._get_Fg_loss(feed_dict, graph_repr)
            sub_losses['Fg_loss'] += self._get_Fg_loss(feed_dict, masked_graph_repr)
        if 'Bar' in self.pretrain_tasks:
            sub_losses['Bar_loss'] = self._get_Bar_loss(feed_dict, node_repr)
            sub_losses['Bar_loss'] += self._get_Bar_loss(feed_dict, masked_node_repr)
        if 'Blr' in self.pretrain_tasks:
            sub_losses['Blr_loss'] = self._get_Blr_loss(feed_dict, node_repr)
            sub_losses['Blr_loss'] += self._get_Blr_loss(feed_dict, masked_node_repr)
        if 'Adc' in self.pretrain_tasks:
            sub_losses['Adc_loss'] = self._get_Adc_loss(feed_dict, node_repr)
            sub_losses['Adc_loss'] += self._get_Adc_loss(feed_dict, masked_node_repr)

        geo_loss = None
        if (
            self.geo_consistency_weight > 0
            and 'Bar' in self.pretrain_tasks
            and 'Blr' in self.pretrain_tasks
            and 'Adc' in self.pretrain_tasks
        ):
            geo_loss = self._get_geo_consistency_loss(feed_dict, node_repr)
            sub_losses['Geo_loss'] = geo_loss

        loss = 0
        # Stable task order (avoid dict-order surprises if code changes).
        loss_specs = []
        if 'Cm' in self.pretrain_tasks:
            loss_specs.append(('Cm_loss', self.cm_loss_weight))
        if 'Fg' in self.pretrain_tasks:
            loss_specs.append(('Fg_loss', 1.0))
        if 'Bar' in self.pretrain_tasks:
            loss_specs.append(('Bar_loss', 1.0))
        if 'Blr' in self.pretrain_tasks:
            loss_specs.append(('Blr_loss', 1.0))
        if 'Adc' in self.pretrain_tasks:
            loss_specs.append(('Adc_loss', 1.0))

        loss_list = [sub_losses[name] * weight for name, weight in loss_specs if name in sub_losses]
        if self._mt_balancer is not None and self.training and len(loss_list) > 1:
            loss = self._mt_balancer.combine(torch.stack(loss_list, dim=0))
        else:
            for v in loss_list:
                loss = loss + v
        if geo_loss is not None:
            loss = loss + self.geo_consistency_weight * geo_loss
        if return_subloss:
            return loss, sub_losses
        else:
            return loss
