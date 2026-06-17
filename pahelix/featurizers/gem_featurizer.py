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
| Featurizers for pretrain-gnn.

| Adapted from https://github.com/snap-stanford/pretrain-gnns/tree/master/chem/utils.py
"""

import numpy as np
import networkx as nx
from copy import deepcopy
import pgl
from rdkit.Chem import AllChem

from sklearn.metrics import pairwise_distances
import hashlib
from pahelix.utils.compound_tools import mol_to_geognn_graph_data_MMFF3d, mol_to_geognn_graph_data
from pahelix.utils.compound_tools import Compound3DKit 

import torch
from torch_geometric.data import Data, Batch


def md5_hash(string):
    """tbd"""
    md5 = hashlib.md5(string.encode('utf-8')).hexdigest()
    return int(md5, 16)


def mask_context_of_geognn_graph(
        g, 
        superedge_g,
        target_atom_indices=None, 
        mask_ratio=None, 
        mask_value=0, 
        subgraph_num=None,
        version='gem'):
    """tbd"""
    def get_subgraph_str(g, atom_index, nei_atom_indices, nei_bond_indices):
        """tbd"""
        atomic_num = g.node_feat['atomic_num'].flatten()
        bond_type = g.edge_feat['bond_type'].flatten()
        subgraph_str = 'A' + str(atomic_num[atom_index])
        subgraph_str += 'N' + ':'.join([str(x) for x in np.sort(atomic_num[nei_atom_indices])])
        subgraph_str += 'E' + ':'.join([str(x) for x in np.sort(bond_type[nei_bond_indices])])
        return subgraph_str

    g = deepcopy(g)
    N = g.num_nodes
    E = g.num_edges
    full_atom_indices = np.arange(N)
    full_bond_indices = np.arange(E)

    if target_atom_indices is None:
        masked_size = max(1, int(N * mask_ratio))   # at least 1 atom will be selected.
        target_atom_indices = np.random.choice(full_atom_indices, size=masked_size, replace=False)
    target_labels = []
    Cm_node_i = []
    masked_bond_indices = []
    for atom_index in target_atom_indices:
        left_nei_bond_indices = full_bond_indices[g.edges[:, 0] == atom_index]
        right_nei_bond_indices = full_bond_indices[g.edges[:, 1] == atom_index]
        nei_bond_indices = np.append(left_nei_bond_indices, right_nei_bond_indices)
        left_nei_atom_indices = g.edges[left_nei_bond_indices, 1]
        right_nei_atom_indices = g.edges[right_nei_bond_indices, 0]
        nei_atom_indices = np.append(left_nei_atom_indices, right_nei_atom_indices)

        if version == 'gem':
            subgraph_str = get_subgraph_str(g, atom_index, nei_atom_indices, nei_bond_indices)
            subgraph_id = md5_hash(subgraph_str) % subgraph_num
            target_label = subgraph_id
        else:
            raise ValueError(version)
        
        target_labels.append(target_label)
        Cm_node_i.append([atom_index])
        Cm_node_i.append(nei_atom_indices)
        masked_bond_indices.append(nei_bond_indices)
    
    target_atom_indices = np.array(target_atom_indices)
    target_labels = np.array(target_labels)
    Cm_node_i = np.concatenate(Cm_node_i, 0)
    masked_bond_indices = np.concatenate(masked_bond_indices, 0)
    for name in g.node_feat:
        g.node_feat[name][Cm_node_i] = mask_value
    for name in g.edge_feat:
        g.edge_feat[name][masked_bond_indices] = mask_value

    # mask superedge_g
    full_superedge_indices = np.arange(superedge_g.num_edges)
    masked_superedge_indices = []
    for bond_index in masked_bond_indices:
        left_indices = full_superedge_indices[superedge_g.edges[:, 0] == bond_index]
        right_indices = full_superedge_indices[superedge_g.edges[:, 1] == bond_index]
        masked_superedge_indices.append(np.append(left_indices, right_indices))
    masked_superedge_indices = np.concatenate(masked_superedge_indices, 0)
    for name in superedge_g.edge_feat:
        superedge_g.edge_feat[name][masked_superedge_indices] = mask_value
    return [g, superedge_g, target_atom_indices, target_labels]
    

def get_pretrain_bond_angle(edges, atom_poses):
    """tbd"""
    def _get_angle(vec1, vec2):
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0
        vec1 = vec1 / (norm1 + 1e-5)    # 1e-5: prevent numerical errors
        vec2 = vec2 / (norm2 + 1e-5)
        angle = np.arccos(np.dot(vec1, vec2))
        return angle
    def _add_item(
            node_i_indices, node_j_indices, node_k_indices, bond_angles, 
            node_i_index, node_j_index, node_k_index):
        node_i_indices += [node_i_index, node_k_index]
        node_j_indices += [node_j_index, node_j_index]
        node_k_indices += [node_k_index, node_i_index]
        pos_i = atom_poses[node_i_index]
        pos_j = atom_poses[node_j_index]
        pos_k = atom_poses[node_k_index]
        angle = _get_angle(pos_i - pos_j, pos_k - pos_j)
        bond_angles += [angle, angle]

    E = len(edges)
    node_i_indices = []
    node_j_indices = []
    node_k_indices = []
    bond_angles = []
    for edge_i in range(E - 1):
        for edge_j in range(edge_i + 1, E):
            a0, a1 = edges[edge_i]
            b0, b1 = edges[edge_j]
            if a0 == b0 and a1 == b1:
                continue
            if a0 == b1 and a1 == b0:
                continue
            if a0 == b0:
                _add_item(
                        node_i_indices, node_j_indices, node_k_indices, bond_angles,
                        a1, a0, b1)
            if a0 == b1:
                _add_item(
                        node_i_indices, node_j_indices, node_k_indices, bond_angles,
                        a1, a0, b0)
            if a1 == b0:
                _add_item(
                        node_i_indices, node_j_indices, node_k_indices, bond_angles,
                        a0, a1, b1)
            if a1 == b1:
                _add_item(
                        node_i_indices, node_j_indices, node_k_indices, bond_angles,
                        a0, a1, b0)
    node_ijk = np.array([node_i_indices, node_j_indices, node_k_indices])
    uniq_node_ijk, uniq_index = np.unique(node_ijk, return_index=True, axis=1)
    node_i_indices, node_j_indices, node_k_indices = uniq_node_ijk
    bond_angles = np.array(bond_angles)[uniq_index]
    return [node_i_indices, node_j_indices, node_k_indices, bond_angles]


class GeoPredTransformFn(object):
    """Gen features for downstream model"""
    def __init__(self, pretrain_tasks, mask_ratio, verbose: bool = False):
        self.pretrain_tasks = pretrain_tasks
        self.mask_ratio = mask_ratio
        self.verbose = bool(verbose)

    def prepare_pretrain_task(self, data):
        """
        prepare data for pretrain task
        """
        node_i, node_j, node_k, bond_angles = \
                get_pretrain_bond_angle(data['edges'], data['atom_pos'])
        data['Ba_node_i'] = node_i
        data['Ba_node_j'] = node_j
        data['Ba_node_k'] = node_k
        data['Ba_bond_angle'] = bond_angles

        data['Bl_node_i'] = np.array(data['edges'][:, 0])
        data['Bl_node_j'] = np.array(data['edges'][:, 1])
        data['Bl_bond_length'] = np.array(data['bond_length'])

        n = len(data['atom_pos'])
        dist_matrix = pairwise_distances(data['atom_pos'])
        indice = np.repeat(np.arange(n).reshape([-1, 1]), n, axis=1)
        data['Ad_node_i'] = indice.reshape([-1, 1])
        data['Ad_node_j'] = indice.T.reshape([-1, 1])
        data['Ad_atom_dist'] = dist_matrix.reshape([-1, 1])
        return data

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data.
        Args:
            raw_data: It contains smiles and label,we convert smiles 
            to mol by rdkit,then convert mol to graph data.
        Returns:
            data: It contains reshape label and smiles.
        """
        smiles = raw_data
        if self.verbose:
            print('smiles', smiles)
        mol = AllChem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Strict MMFF: if MMFF 3D fails or no converged conformer, drop this molecule.
        # This avoids caching low-quality 2D fallback geometries for pretraining.
        if len(mol.GetAtoms()) > 400:
            return None
        new_mol, atom_poses, ok = Compound3DKit.get_MMFF_atom_poses(
            mol, numConfs=10, strict=True, return_success=True
        )
        if (not ok) or (new_mol is None) or (atom_poses is None):
            return None
        data = mol_to_geognn_graph_data(new_mol, np.array(atom_poses, dtype=np.float32), dir_type='HT')
        data['smiles'] = smiles
        data = self.prepare_pretrain_task(data)
        return data


class GeoPredCollateFn(object):
    """tbd"""
    def __init__(self,
             atom_names,
             bond_names, 
             bond_float_names,
             bond_angle_float_names,
             pretrain_tasks, 
             mask_ratio, 
             Cm_vocab):
        self.atom_names = atom_names
        self.bond_names = bond_names
        self.bond_float_names = bond_float_names
        self.pretrain_tasks = pretrain_tasks
        self.mask_ratio = mask_ratio
        self.Cm_vocab = Cm_vocab
        self.bond_angle_float_names = bond_angle_float_names
        
    def _flat_shapes(self, d):
        """TODO: reshape due to pgl limitations on the shape"""
        for name in d:
            d[name] = d[name].reshape([-1])

    def __call__(self, batch_data_list):
        """tbd"""
        atom_bond_graph_list = []
        bond_angle_graph_list = []
        masked_atom_bond_graph_list = []
        masked_bond_angle_graph_list = []
        Cm_node_i = []
        Cm_context_id = []
        Fg_morgan = []
        Fg_daylight = []
        Fg_maccs = []
        Ba_node_i = []
        Ba_node_j = []
        Ba_node_k = []
        Ba_bond_angle = []
        Bl_node_i = []
        Bl_node_j = []
        Bl_bond_length = []
        Ad_node_i = []
        Ad_node_j = []
        Ad_atom_dist = []

        node_count = 0
        for data in batch_data_list:
            N = len(data[self.atom_names[0]])
            E = len(data['edges'])

            # Original PGL graph creation logic:
            ab_g_pgl = pgl.graph.Graph(num_nodes=N,
                    edges = data['edges'],
                    node_feat={name: data[name].reshape([-1, 1]) for name in self.atom_names},
                    edge_feat={name: data[name].reshape([-1, 1]) for name in self.bond_names + self.bond_float_names})
            ba_g_pgl = pgl.graph.Graph(num_nodes=E,
                    edges=data['BondAngleGraph_edges'],
                    node_feat={},
                    edge_feat={name: data[name].reshape([-1, 1]) for name in self.bond_angle_float_names})
            
            masked_ab_g_pgl, masked_ba_g_pgl, mask_node_i, context_id = mask_context_of_geognn_graph(
                    ab_g_pgl, ba_g_pgl, mask_ratio=self.mask_ratio, subgraph_num=self.Cm_vocab)
            
            # Convert PGL graphs to PyG Data objects for batching
            atom_bond_graph_list.append(self._pgl_to_pyg_data(ab_g_pgl, N, E, self.atom_names, self.bond_names + self.bond_float_names))
            bond_angle_graph_list.append(self._pgl_to_pyg_data(ba_g_pgl, E, len(data['BondAngleGraph_edges']), [], self.bond_angle_float_names))
            masked_atom_bond_graph_list.append(self._pgl_to_pyg_data(masked_ab_g_pgl, N, E, self.atom_names, self.bond_names + self.bond_float_names))
            masked_bond_angle_graph_list.append(self._pgl_to_pyg_data(masked_ba_g_pgl, E, len(data['BondAngleGraph_edges']), [], self.bond_angle_float_names))

            if 'Cm' in self.pretrain_tasks:
                Cm_node_i.append(mask_node_i + node_count)
                Cm_context_id.append(context_id)
            if 'Fg' in self.pretrain_tasks:
                Fg_morgan.append(data['morgan_fp'])
                Fg_daylight.append(data['daylight_fg_counts'])
                Fg_maccs.append(data['maccs_fp'])
            if 'Bar' in self.pretrain_tasks:
                Ba_node_i.append(data['Ba_node_i'] + node_count)
                Ba_node_j.append(data['Ba_node_j'] + node_count)
                Ba_node_k.append(data['Ba_node_k'] + node_count)
                Ba_bond_angle.append(data['Ba_bond_angle'])
            if 'Blr' in self.pretrain_tasks:
                Bl_node_i.append(data['Bl_node_i'] + node_count)
                Bl_node_j.append(data['Bl_node_j'] + node_count)
                Bl_bond_length.append(data['Bl_bond_length'])
            if 'Adc' in self.pretrain_tasks:
                Ad_node_i.append(data['Ad_node_i'] + node_count)
                Ad_node_j.append(data['Ad_node_j'] + node_count)
                Ad_atom_dist.append(data['Ad_atom_dist'])

            node_count += N

        graph_dict = {}    
        feed_dict = {}
        
        graph_dict['atom_bond_graph'] = Batch.from_data_list(atom_bond_graph_list)
        graph_dict['bond_angle_graph'] = Batch.from_data_list(bond_angle_graph_list)
        graph_dict['masked_atom_bond_graph'] = Batch.from_data_list(masked_atom_bond_graph_list)
        graph_dict['masked_bond_angle_graph'] = Batch.from_data_list(masked_bond_angle_graph_list)

        if 'Cm' in self.pretrain_tasks:
            feed_dict['Cm_node_i'] = torch.tensor(np.concatenate(Cm_node_i, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Cm_context_id'] = torch.tensor(np.concatenate(Cm_context_id, 0).reshape(-1), dtype=torch.long)
        if 'Fg' in self.pretrain_tasks:
            feed_dict['Fg_morgan'] = torch.tensor(np.array(Fg_morgan, 'float32'), dtype=torch.float)
            feed_dict['Fg_daylight'] = torch.tensor((np.array(Fg_daylight) > 0).astype('float32'), dtype=torch.float)
            feed_dict['Fg_maccs'] = torch.tensor(np.array(Fg_maccs, 'float32'), dtype=torch.float)
        if 'Bar' in self.pretrain_tasks:
            feed_dict['Ba_node_i'] = torch.tensor(np.concatenate(Ba_node_i, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Ba_node_j'] = torch.tensor(np.concatenate(Ba_node_j, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Ba_node_k'] = torch.tensor(np.concatenate(Ba_node_k, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Ba_bond_angle'] = torch.tensor(np.concatenate(Ba_bond_angle, 0).reshape(-1, 1).astype('float32'), dtype=torch.float)
        if 'Blr' in self.pretrain_tasks:
            feed_dict['Bl_node_i'] = torch.tensor(np.concatenate(Bl_node_i, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Bl_node_j'] = torch.tensor(np.concatenate(Bl_node_j, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Bl_bond_length'] = torch.tensor(np.concatenate(Bl_bond_length, 0).reshape(-1, 1).astype('float32'), dtype=torch.float)
        if 'Adc' in self.pretrain_tasks:
            feed_dict['Ad_node_i'] = torch.tensor(np.concatenate(Ad_node_i, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Ad_node_j'] = torch.tensor(np.concatenate(Ad_node_j, 0).reshape(-1).astype('int64'), dtype=torch.long)
            feed_dict['Ad_atom_dist'] = torch.tensor(np.concatenate(Ad_atom_dist, 0).reshape(-1).astype('float32'), dtype=torch.float)
        return graph_dict, feed_dict

    def _pgl_to_pyg_data(self, pgl_graph, num_nodes, num_edges, node_feat_names, edge_feat_names):
        """Converts a PGLGraph object to a PyG Data object."""
        # Categorical node features for 'x'
        x_categorical_tensors = []
        for name in node_feat_names:
            if name in pgl_graph.node_feat:
                # node_feat/name are already int64 numpy arrays in this codebase.
                x_categorical_tensors.append(torch.from_numpy(pgl_graph.node_feat[name]))
        x = torch.cat(x_categorical_tensors, dim=-1) if len(x_categorical_tensors) > 0 else torch.empty((num_nodes, 0), dtype=torch.long)

        # Categorical edge features for 'edge_attr'
        edge_attr_categorical_tensors = []
        # Float edge features for 'bond_float_features' and 'bond_angle_float_features'
        bond_float_features_dict = {}
        bond_angle_float_features_dict = {}

        for name in edge_feat_names:
            if name in pgl_graph.edge_feat:
                if name in self.bond_names:
                    edge_attr_categorical_tensors.append(torch.from_numpy(pgl_graph.edge_feat[name]))
                elif name in self.bond_float_names:
                    bond_float_features_dict[name] = torch.from_numpy(pgl_graph.edge_feat[name])
                elif name in self.bond_angle_float_names:
                    bond_angle_float_features_dict[name] = torch.from_numpy(pgl_graph.edge_feat[name])
        
        edge_attr = torch.cat(edge_attr_categorical_tensors, dim=-1) if len(edge_attr_categorical_tensors) > 0 else torch.empty((num_edges, 0), dtype=torch.long)
        edge_index = torch.from_numpy(pgl_graph.edges).t().contiguous() if pgl_graph.edges.shape[0] > 0 else torch.empty((2, 0), dtype=torch.long)
        
        pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        pyg_data.bond_float_features = bond_float_features_dict
        pyg_data.bond_angle_float_features = bond_angle_float_features_dict
        
        return pyg_data

