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
downstream featurizer
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Data, Batch

from pahelix.utils.compound_tools import (
    mol_to_geognn_graph_data_MMFF3d,
    mol_to_geognn_graph_data_raw3d,
    mol_to_geognn_graph_data,
)


class DownstreamTransformFn(object):
    """Gen features for downstream model"""
    def __init__(self, is_inference=False):
        self.is_inference = is_inference

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data.
        Args:
            raw_data:
                - default: contains 'smiles' (+ 'label'), we build an RDKit mol and generate MMFF 3D.
                - optional: may contain 'mol' (RDKit mol, possibly with a 3D conformer).
                - optional: may contain 'atom_pos' or 'xyz' (N x 3 coordinates). When provided, we
                  will use these coordinates directly instead of generating MMFF 3D.
        Returns:
            data: It contains reshape label and smiles.
        """
        smiles = raw_data.get('smiles', None)
        mol = raw_data.get('mol', None)

        # Build mol from smiles if needed
        if mol is None:
            if smiles is None:
                return None
            mol = AllChem.MolFromSmiles(smiles)
            if mol is None:
                return None

        # Recover/compute smiles if missing
        if smiles is None:
            try:
                smiles = Chem.MolToSmiles(mol)
            except Exception:
                smiles = ""

        # Prefer externally-provided 3D coordinates (e.g., from XYZ) when available.
        atom_pos = raw_data.get('atom_pos', None)
        if atom_pos is None:
            atom_pos = raw_data.get('xyz', None)

        if atom_pos is not None:
            atom_pos = np.asarray(atom_pos, dtype=np.float32)
            # Basic sanity check; fall back to MMFF3D if incompatible.
            if atom_pos.ndim == 2 and atom_pos.shape[1] == 3 and atom_pos.shape[0] == mol.GetNumAtoms():
                data = mol_to_geognn_graph_data(mol, atom_pos, dir_type='HT')
            else:
                data = mol_to_geognn_graph_data_MMFF3d(mol)
        else:
            # Use raw 3D conformer if present; otherwise generate MMFF 3D.
            try:
                if mol.GetNumConformers() > 0:
                    data = mol_to_geognn_graph_data_raw3d(mol)
                else:
                    data = mol_to_geognn_graph_data_MMFF3d(mol)
            except Exception:
                data = mol_to_geognn_graph_data_MMFF3d(mol)

        if not self.is_inference:
            data['label'] = np.asarray(raw_data['label']).reshape([-1])
        data['smiles'] = smiles
        return data


class DownstreamCollateFn(object):
    """CollateFn for downstream model"""
    def __init__(
            self, 
            atom_names, 
            bond_names, 
            bond_float_names,
            bond_angle_float_names,
            task_type,
            aux_targets=None,
            is_inference=False):
        self.atom_names = atom_names
        self.bond_names = bond_names
        self.bond_float_names = bond_float_names
        self.bond_angle_float_names = bond_angle_float_names
        self.task_type = task_type
        # Optional auxiliary targets pulled from dataset dict (e.g., 'morgan_fp')
        self.aux_targets = list(aux_targets) if aux_targets is not None else []
        self.is_inference = is_inference

    def _flat_shapes(self, d):
        """TODO: reshape due to pgl limitations on the shape"""
        for name in d:
            d[name] = d[name].reshape([-1])
    
    def __call__(self, data_list):
        """
        Collate features about a sublist of graph data and return join_graph, 
        masked_node_indice and masked_node_labels.
        Args:
            data_list : the graph data in gen_features.for data in data_list,
            create node features and edge features according to pgl graph,and then 
            use graph wrapper to feed join graph, then the label can be arrayed to batch label.
        Returns:
            The batch data contains finetune label and valid,which are 
            collected from batch_label and batch_valid.  
        """
        atom_bond_graph_list = []
        bond_angle_graph_list = []
        label_list = []
        aux_buf = {k: [] for k in self.aux_targets}
        for data in data_list:
            # atom/bond node features -> node matrix (num_nodes, num_atom_features)
            ab_node_feats = []
            for name in self.atom_names:
                # Avoid unnecessary copies: most fields are already numpy arrays.
                feat = np.asarray(data[name]).reshape(-1)  # ensure 1D
                ab_node_feats.append(feat)
            if len(ab_node_feats) > 0:
                ab_x = np.stack(ab_node_feats, axis=1).astype(np.float32, copy=False)
                ab_x = torch.from_numpy(ab_x)
            else:
                ab_x = None

            # edges and edge features for atom-bond graph
            edges = np.asarray(data['edges'], dtype=np.int64).T.copy()  # shape (2, E)
            edge_index = torch.from_numpy(edges)

            # Separate categorical bond features and float bond features
            ab_edge_feats_categorical = []
            bond_float_features_dict = {}

            for name in self.bond_names:
                feat = np.asarray(data[name]).reshape(-1)
                ab_edge_feats_categorical.append(feat)
            if len(ab_edge_feats_categorical) > 0:
                ab_edge_attr = np.stack(ab_edge_feats_categorical, axis=1).astype(np.float32, copy=False)
                ab_edge_attr = torch.from_numpy(ab_edge_attr)
            else:
                ab_edge_attr = None

            for name in self.bond_float_names:
                feat = np.asarray(data[name], dtype=np.float32).reshape(-1)
                bond_float_features_dict[name] = torch.from_numpy(feat).unsqueeze(-1) # Unsqueeze to match expected shape for model

            ab_g = Data(x=ab_x, edge_index=edge_index, edge_attr=ab_edge_attr)
            # Assign bond_float_features as a dictionary attribute
            ab_g.bond_float_features = bond_float_features_dict

            # bond-angle graph: nodes correspond to bonds
            ba_num_nodes = len(data['edges'])
            ba_edges = np.asarray(data['BondAngleGraph_edges'], dtype=np.int64).T.copy()
            ba_edge_index = torch.from_numpy(ba_edges)
            ba_edge_feats = []
            bond_angle_float_features_dict = {}

            for name in self.bond_angle_float_names:
                feat = np.asarray(data[name], dtype=np.float32).reshape(-1)
                bond_angle_float_features_dict[name] = torch.from_numpy(feat).unsqueeze(-1) # Unsqueeze to match expected shape for model
            
            # Bond angle graph might have edge_attr if needed, but for now we're explicitly setting bond_angle_float_features
            # If there were categorical bond angle features, they'd go into ba_edge_attr
            ba_edge_attr = None # Assuming no categorical bond angle features for now

            # bond-angle nodes may not have node features; set x=None
            ba_g = Data(x=None, edge_index=ba_edge_index, edge_attr=ba_edge_attr, num_nodes=ba_num_nodes)
            # Assign bond_angle_float_features as a dictionary attribute
            ba_g.bond_angle_float_features = bond_angle_float_features_dict

            atom_bond_graph_list.append(ab_g)
            bond_angle_graph_list.append(ba_g)
            if not self.is_inference:
                label_list.append(data['label'])
                for k in self.aux_targets:
                    if k not in data:
                        raise KeyError(
                            f"Aux target '{k}' not found in sample keys. "
                            f"Available keys example: {list(data.keys())[:20]}"
                        )
                    aux_buf[k].append(np.asarray(data[k]))

        atom_bond_graph = Batch.from_data_list(atom_bond_graph_list)
        bond_angle_graph = Batch.from_data_list(bond_angle_graph_list)

        # NOTE: original code flattened dict shapes due to pgl; here data is built with correct shapes.
        # keep placeholder call to match original intention (no-op here)
        # If needed to mimic, we could expose node/edge feature dicts, but PyG uses x/edge_attr.

        if not self.is_inference:
            if self.task_type == 'class':
                labels = np.array(label_list)
                # label: -1 -> 0, 1 -> 1
                labels = ((labels + 1.0) / 2)
                valids = (labels != 0.5)
                if len(self.aux_targets) > 0:
                    aux = {k: np.stack(aux_buf[k], axis=0) for k in self.aux_targets}
                    return [atom_bond_graph, bond_angle_graph, valids, labels, aux]
                return [atom_bond_graph, bond_angle_graph, valids, labels]
            else:
                labels = np.array(label_list, 'float32')
                if len(self.aux_targets) > 0:
                    aux = {k: np.stack(aux_buf[k], axis=0) for k in self.aux_targets}
                    return atom_bond_graph, bond_angle_graph, labels, aux
                return atom_bond_graph, bond_angle_graph, labels
        else:
            return atom_bond_graph, bond_angle_graph