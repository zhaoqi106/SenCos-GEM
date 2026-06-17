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
import pgl
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Data, Batch

from pahelix.utils.compound_tools import mol_to_graph_data


class AttrmaskTransformFn(object):
    """Gen features for attribute mask model of pretrain gnns"""
    def __init__(self, atom_names, bond_names):
        super().__init__()
        self.atom_names = atom_names
        self.bond_names = bond_names

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data.

        Args:
            raw_data: It contains smiles and label,we convert smiles to mol
            by rdkit,then convert mol to graph data.
        
        Returns:
            data: It contains reshape label and smiles.
        """
        smiles = raw_data['smiles']
        mol = AllChem.MolFromSmiles(smiles)
        if mol is None:
            return None
        data = mol_to_graph_data(mol)
        # Convert the dictionary output from mol_to_graph_data to a PyG Data object
        node_feat = torch.cat([torch.tensor(data[name].reshape(-1, 1), dtype=torch.long) for name in self.atom_names], dim=-1)
        edge_index = torch.tensor(data['edges'], dtype=torch.long).t().contiguous()
        edge_feat = torch.cat([torch.tensor(data[name].reshape(-1, 1), dtype=torch.long) for name in self.bond_names], dim=-1)
        pyg_data = Data(x=node_feat, edge_index=edge_index, edge_attr=edge_feat)
        return pyg_data


class AttrmaskCollateFn(object):
    """CollateFn for attribute mask model of pretrain gnns"""
    def __init__(self, atom_names, bond_names, mask_ratio=0.15):
        self.atom_names = atom_names
        self.bond_names = bond_names
        self.mask_ratio = mask_ratio
    
    def __call__(self, data_list):
        """
        Collate features about a sublist of graph data and return join_graph, 
        masked_node_indice and masked_node_labels.

        Args:
            data_list: a list of PyG Data objects (already transformed by AttrmaskTransformFn).

        Returns:
            The batch data contains finetune label and valid,which are 
            collected from batch_label and batch_valid.
        """
        pyg_list = data_list
        batch = Batch.from_data_list(pyg_list)
        N = batch.num_nodes
        masked_size = int(N * self.mask_ratio)
        masked_node_indice = np.random.choice(range(N), size=masked_size, replace=False)
        masked_node_labels = batch.x[masked_node_indice][:, 0] 
        batch.x[masked_node_indice, 0] = 0
        return batch, masked_node_indice, masked_node_labels


class SupervisedTransformFn(object):
    """Gen features for supervised model of pretrain gnns"""
    def __init__(self, atom_names, bond_names):
        super().__init__()
        self.atom_names = atom_names
        self.bond_names = bond_names

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data with label.
        """
        smiles, label = raw_data['smiles'], raw_data['label']
        mol = AllChem.MolFromSmiles(smiles)
        if mol is None:
            return None
        data = mol_to_graph_data(mol)
        
        # Convert the dictionary output from mol_to_graph_data to a PyG Data object
        node_feat = torch.cat([torch.tensor(data[name].reshape(-1, 1), dtype=torch.long) for name in self.atom_names], dim=-1)
        edge_index = torch.tensor(data['edges'], dtype=torch.long).t().contiguous()
        edge_feat = torch.cat([torch.tensor(data[name].reshape(-1, 1), dtype=torch.long) for name in self.bond_names], dim=-1)
        pyg_data = Data(x=node_feat, edge_index=edge_index, edge_attr=edge_feat)
        pyg_data.y = torch.tensor(label.reshape([1, -1]), dtype=torch.float) # Add label as 'y'

        return pyg_data


class SupervisedCollateFn(object):
    """CollateFn for supervised model of pretrain gnns, adapted for PyG Data objects"""
    def __init__(self, atom_names, bond_names):
        # atom_names and bond_names are not directly used here since PyG Data objects have x, edge_attr
        # but we keep them for compatibility with the signature if needed for other parts
        self.atom_names = atom_names
        self.bond_names = bond_names
    
    def __call__(self, data_list):
        """
        Collate a sublist of PyG Data objects into a single PyG Batch object
        and extract labels.

        Args:
            data_list: a list of PyG Data objects (already transformed by SupervisedTransformFn).

        Returns:
            A tuple containing:
            - batch: A PyG Batch object containing all graphs.
            - labels: A torch.Tensor of concatenated labels.
            - valids: A torch.Tensor indicating valid labels.
        """
        # Create a batch of graphs from the list of PyG Data objects
        batch = Batch.from_data_list(data_list)
        labels = torch.cat([data.y for data in data_list], dim=0)

        # Create valids tensor. Assuming 0.5 is the blank/invalid label value as in original implementation
        valids = (labels != 0.5).float()
        # Adjust labels to be 0 or 1 if original values were -1, 0, 1
        labels = (labels + 1.0) / 2 # Original implementation maps -1 to 0, 1 to 1

        return batch, labels, valids

