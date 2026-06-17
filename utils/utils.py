import numpy as np
import torch
from torch_geometric.data import Data, Batch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DownstreamCollateFn(object):
    def __init__(self, task_type='regr', is_inference=True):
        self.atom_names = ["atomic_num", "formal_charge", "degree", "chiral_tag", "total_numHs", "is_aromatic",
                           "hybridization"]
        self.bond_names = ["bond_dir", "bond_type", "is_in_ring"]
        self.bond_float_names = ["bond_length"]
        self.bond_angle_float_names = ["bond_angle"]

        self.task_type = task_type
        self.is_inference = is_inference

    def __call__(self, data_list):
        atom_bond_graph_list = []
        bond_angle_graph_list = []
        compound_class_list = []

        for data in data_list:
            compound_class_list.append(data['Label'])
            data_graph = data['Graph']

            # Convert edges to PyG format (edge_index)
            edges = np.array(data_graph['edges'], dtype=np.int64).T
            edge_index = torch.tensor(edges, dtype=torch.long, device=device)

            ab_node_feat = {name: torch.tensor(data_graph[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.atom_names}
            ab_edge_feat = {name: torch.tensor(data_graph[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.bond_names + self.bond_float_names}

            ab_g = Data(edge_index=edge_index, num_nodes=len(data_graph[self.atom_names[0]]))
            ab_g.node_feat = ab_node_feat
            ab_g.edge_feat = ab_edge_feat

            ba_edges = np.array(data_graph['BondAngleGraph_edges'], dtype=np.int64).T
            ba_edge_index = torch.tensor(ba_edges, dtype=torch.long, device=device)

            ba_edge_feat = {name: torch.tensor(data_graph[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.bond_angle_float_names}

            ba_g = Data(edge_index=ba_edge_index, num_nodes=len(data_graph['edges']))
            ba_g.edge_feat = ba_edge_feat
            ba_g.node_feat = {}

            atom_bond_graph_list.append(ab_g)
            bond_angle_graph_list.append(ba_g)

        atom_bond_graph = Batch.from_data_list(atom_bond_graph_list)
        bond_angle_graph = Batch.from_data_list(bond_angle_graph_list)

        return atom_bond_graph, bond_angle_graph, torch.tensor(compound_class_list, dtype=torch.float, device=device)


class ContrastiveLearningCollateFn(object):
    def __init__(self, task_type='regr', is_inference=True):
        atom_names = ["atomic_num", "formal_charge", "degree", "chiral_tag", "total_numHs", "is_aromatic",
                      "hybridization"]
        bond_names = ["bond_dir", "bond_type", "is_in_ring"]
        bond_float_names = ["bond_length"]
        bond_angle_float_names = ["bond_angle"]

        self.atom_names = atom_names
        self.bond_names = bond_names
        self.bond_float_names = bond_float_names
        self.bond_angle_float_names = bond_angle_float_names
        self.task_type = task_type
        self.is_inference = is_inference

    def data_to_gs(self, data_item):
        data = data_item['Graph']

        # Convert edges to PyG format (edge_index)
        edges = np.array(data['edges'], dtype=np.int64).T
        edge_index = torch.tensor(edges, dtype=torch.long, device=device)

        ab_node_feat = {name: torch.tensor(data[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.atom_names}
        ab_edge_feat = {name: torch.tensor(data[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.bond_names + self.bond_float_names}

        ab_g = Data(edge_index=edge_index, num_nodes=len(data[self.atom_names[0]]))
        ab_g.node_feat = ab_node_feat
        ab_g.edge_feat = ab_edge_feat

        ba_edges = np.array(data['BondAngleGraph_edges'], dtype=np.int64).T
        ba_edge_index = torch.tensor(ba_edges, dtype=torch.long, device=device)

        ba_edge_feat = {name: torch.tensor(data[name].reshape([-1, 1]), dtype=torch.float, device=device) for name in self.bond_angle_float_names}

        ba_g = Data(edge_index=ba_edge_index, num_nodes=len(data['edges']))
        ba_g.edge_feat = ba_edge_feat
        ba_g.node_feat = {}

        return ab_g, ba_g

    def __call__(self, data_list):
        anchor_atom_bond_graph_list = []
        anchor_bond_angle_graph_list = []
        positive_atom_bond_graph_list = []
        positive_bond_angle_graph_list = []
        negative_atom_bond_graph_list = []
        negative_bond_angle_graph_list = []
        compound_class_list = []
        for data in data_list:
            anchor = data[0]
            positive = data[1]
            negative = data[2]
            compound_class_list.append(anchor['Label'])

            anchor_ab_g, anchor_ba_g = self.data_to_gs(anchor)
            positive_ab_g, positive_ba_g = self.data_to_gs(positive)
            negative_ab_g, negative_ba_g = self.data_to_gs(negative)

            anchor_atom_bond_graph_list.append(anchor_ab_g)
            anchor_bond_angle_graph_list.append(anchor_ba_g)
            positive_atom_bond_graph_list.append(positive_ab_g)
            positive_bond_angle_graph_list.append(positive_ba_g)
            negative_atom_bond_graph_list.append(negative_ab_g)
            negative_bond_angle_graph_list.append(negative_ba_g)

        anchor_atom_bond_graph = Batch.from_data_list(anchor_atom_bond_graph_list)
        anchor_bond_angle_graph = Batch.from_data_list(anchor_bond_angle_graph_list)

        positive_atom_bond_graph = Batch.from_data_list(positive_atom_bond_graph_list)
        positive_bond_angle_graph = Batch.from_data_list(positive_bond_angle_graph_list)

        negative_atom_bond_graph = Batch.from_data_list(negative_atom_bond_graph_list)
        negative_bond_angle_graph = Batch.from_data_list(negative_bond_angle_graph_list)

        return anchor_atom_bond_graph, anchor_bond_angle_graph, \
            positive_atom_bond_graph, positive_bond_angle_graph,\
            negative_atom_bond_graph, negative_bond_angle_graph,\
            torch.tensor(compound_class_list, dtype=torch.float, device=device)

