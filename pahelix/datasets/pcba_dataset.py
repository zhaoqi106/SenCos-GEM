#!/usr/bin/python
#-*-coding:utf-8-*-
#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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
Processing of PCBA dataset (MoleculeNet / DeepChem).

PCBA is a large multi-task classification dataset (~438k compounds, 128 tasks).
The raw CSV contains:
  - many task columns named like "PCBA-1030", ...
  - "mol_id"
  - "smiles"

Label convention used across ChemRL/GEM classification datasets:
  - positive:  1
  - negative: -1   (converted from 0)
  - missing:   0   (converted from NaN)

You can download the dataset from:
http://moleculenet.ai/datasets-1
"""

import os
from os.path import join

import pandas as pd

from pahelix.datasets.inmemory_dataset import InMemoryDataset

__all__ = ["get_default_pcba_task_names", "load_pcba_dataset"]


def _find_pcba_csv(raw_path: str) -> str:
    """Find pcba csv file under raw/ (supports .csv and .csv.gz)."""
    for name in ("pcba.csv", "pcba.csv.gz", "PCBA.csv", "PCBA.csv.gz"):
        cand = join(raw_path, name)
        if os.path.isfile(cand):
            return cand
    # fallback: first csv-like file
    for fn in os.listdir(raw_path):
        if fn.endswith(".csv") or fn.endswith(".csv.gz"):
            return join(raw_path, fn)
    raise FileNotFoundError(f"No pcba csv found under: {raw_path}")


def get_default_pcba_task_names(data_path: str):
    """Get default PCBA task names by reading CSV header."""
    raw_path = join(data_path, "raw")
    csv_path = _find_pcba_csv(raw_path)
    input_df = pd.read_csv(csv_path, sep=",", nrows=0)
    cols = list(input_df.columns)
    # tasks are all columns except identifiers
    return [c for c in cols if c not in ("mol_id", "smiles")]


def load_pcba_dataset(data_path: str, task_names=None):
    """Load pcba dataset and return an InMemoryDataset."""
    if task_names is None:
        task_names = get_default_pcba_task_names(data_path)

    raw_path = join(data_path, "raw")
    csv_path = _find_pcba_csv(raw_path)
    input_df = pd.read_csv(csv_path, sep=",")

    smiles_list = input_df["smiles"].fillna("").astype(str)
    labels = input_df[task_names]
    # Convert MoleculeNet convention (0/1 with NaN) -> GEM convention (-1/1 with 0 missing).
    labels = labels.replace(0, -1)  # negative: 0 -> -1
    labels = labels.fillna(0)       # missing: NaN -> 0

    data_list = []
    label_values = labels.values
    for i in range(len(smiles_list)):
        data_list.append({"smiles": smiles_list.iloc[i], "label": label_values[i]})
    return InMemoryDataset(data_list)

