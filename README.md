# SenCos-GEM

SenCos-GEM is a geometry-enhanced graph neural network for molecular property prediction. It builds on a GeoGNN molecular encoder and combines SENet, GraphFiLM, and a law-of-cosines geometry consistency objective for molecular pretraining and downstream classification/regression fine-tuning.

## Overview

The main data flow is:

```text
SMILES / molecular structure
→ atom-bond graph
→ bond-angle graph
→ GeoGNN encoder
→ graph_repr / edge_repr
→ SENet graph-channel recalibration
→ GraphFiLM edge-conditioned modulation
→ MLP prediction head
→ classification or regression output
```

Core modules:

- `GeoGNNModel`: geometry-aware molecular graph encoder in `pahelix/model_zoo/gem_model.py`
- `GraphSEBlock`: per-layer SE block inside GeoGNN, initialized as identity scaling
- `DownstreamGraphFiLMSENETModel`: GraphFiLM+SENet downstream prediction model in `pretrained_compound/ChemRL/GEM/src/model_graphfilmsenet.py`
- `GeoPredModel`: pretraining model with multi-task geometry prediction and consistency loss

Pretraining tasks:

- `Cm`: context mask prediction
- `Fg`: functional group / molecular fingerprint prediction
- `Bar`: bond angle regression
- `Blr`: bond length regression
- `Adc`: atom distance classification
- `Geo`: law-of-cosines geometry consistency

## Project Structure

```text
SenCos-GEM/
├── data/
│   ├── zinc20m_smiles/              # ZINC20M SMILES data for pretraining
│   └── chemrl_datasets/             # downstream classification/regression datasets
├── pahelix/                         # GeoGNN, molecular features, datasets, utilities
├── pretrained_compound/ChemRL/GEM/
│   ├── pretrain.py                  # SenCos-GEM pretraining entry
│   ├── finetune_graphfilmsenet_class.py
│   ├── finetune_graphfilmsenet_regr.py
│   ├── src/
│   │   ├── model_graphfilmsenet.py  # GraphFiLM+SENet downstream model
│   │   ├── featurizer.py            # molecular graph feature construction
│   │   └── utils.py                 # datasets, metrics, splitters
│   ├── model_configs/
│   │   ├── geognn_l9.json           # GeoGNN encoder config
│   │   ├── pretrain_gem.json        # pretraining task config
│   │   ├── down_mlp2.json           # 2-layer downstream MLP
│   │   └── down_mlp3.json           # 3-layer downstream MLP
│   └── scripts/
│       ├── pretrain.sh              # ZINC20M pretraining script
│       ├── finetune_graphfilmsenet_class.sh
│       └── finetune_graphfilmsenet_regr.sh
├── work/
│   ├── cached_*                     # preprocessed data caches
│   └── pretrain_models/zinc20m/     # pretrained checkpoints
└── output/                          # downstream fine-tuning outputs
```

## Requirements

Run the scripts in a Linux, WSL, or server environment. Main dependencies include:

```text
Python
PyTorch
torch-geometric
torch-scatter
torch-sparse
RDKit
NumPy
Pandas
scikit-learn
tqdm
```

The provided scripts are bash scripts. On Windows, WSL or a Linux server is recommended.

## Data

The full pretraining dataset and benchmark datasets can be downloaded from Baidu Netdisk:

```text
File: SenCos-GEM.zip
Link: https://pan.baidu.com/s/1vXi5Oc4inVFzplwaoDkeYA
Extraction code: airi
```

中文分享信息：

```text
通过网盘分享的文件：SenCos-GEM.zip
链接: https://pan.baidu.com/s/1vXi5Oc4inVFzplwaoDkeYA 提取码: airi
--来自百度网盘超级会员v9的分享
```

Pretraining data is expected at:

```text
data/zinc20m_smiles
```

This directory should contain the ZINC20M SMILES shards.

Downstream datasets are expected at:

```text
data/chemrl_datasets
```

Example dataset paths:

```text
data/chemrl_datasets/bace
data/chemrl_datasets/bbbp
data/chemrl_datasets/freesolv
data/chemrl_datasets/qm9
```

Downstream scripts write preprocessed graph caches to:

```text
work/cached_<dataset>
```

## Pretraining

Run:

```bash
cd pretrained_compound/ChemRL/GEM
bash scripts/pretrain.sh
```

Default pretraining setup:

```text
GPUs: 0,1,2,3,4,5,6,7
data: data/zinc20m_smiles
cache: work/cached_zinc20m_geopred_uncompressed
encoder config: model_configs/geognn_l9.json
pretrain config: model_configs/pretrain_gem.json
checkpoint dir: work/pretrain_models/zinc20m
batch_size: 512
max_epoch: 300
lr: 1e-3
dropout_rate: 0.2
```

Override defaults with environment variables. For example, a short two-GPU smoke test:

```bash
GPU_IDS=0,1 MAX_EPOCH=1 bash scripts/pretrain.sh
```

Checkpoint examples:

```text
work/pretrain_models/zinc20m/epoch46.pth
work/pretrain_models/zinc20m/epoch50.pth
```

## Classification Fine-Tuning

Run:

```bash
cd pretrained_compound/ChemRL/GEM
bash scripts/finetune_graphfilmsenet_class.sh
```

Default classification datasets:

```text
bace bbbp clintox sider tox21 toxcast
```

Select datasets:

```bash
DATASETS="bbbp tox21" bash scripts/finetune_graphfilmsenet_class.sh
```

Select GPUs:

```bash
GPU_IDS=0,1 PROC_PER_GPU=2 bash scripts/finetune_graphfilmsenet_class.sh
```

Default classification checkpoint:

```text
work/pretrain_models/zinc20m/epoch50.pth
```

Classification head:

```text
GraphFiLM+SENet
MLP: down_mlp2 / down_mlp3
hidden_size: 128
head_dropout_rate: 0.2
output activation: Sigmoid
loss: BCE
```

## Regression Fine-Tuning

Run:

```bash
cd pretrained_compound/ChemRL/GEM
bash scripts/finetune_graphfilmsenet_regr.sh
```

Default regression dataset:

```text
freesolv
```

Select datasets:

```bash
DATASETS="freesolv esol qm9" bash scripts/finetune_graphfilmsenet_regr.sh
```

Select GPUs:

```bash
GPU_IDS=0,1 PROC_PER_GPU=4 bash scripts/finetune_graphfilmsenet_regr.sh
```

Default regression checkpoint:

```text
work/pretrain_models/zinc20m/epoch46.pth
```

Regression head:

```text
GraphFiLM+SENet
MLP: down_mlp2 / down_mlp3
hidden_size: 128
head_dropout_rate: 0.0
output: continuous values
loss: MSE or L1
```

## Key Configs

Encoder config:

```text
pretrained_compound/ChemRL/GEM/model_configs/geognn_l9.json
```

Main encoder settings:

```text
embed_dim: 128
layer_num: 8
readout: mean
bond_float_names: bond_length
bond_angle_float_names: bond_angle
se_reduction: 4
```

Pretraining config:

```text
pretrained_compound/ChemRL/GEM/model_configs/pretrain_gem.json
```

Main pretraining settings:

```text
pretrain_tasks: Cm, Fg, Bar, Blr, Adc
mask_ratio: 0.15
geo_consistency_weight: 4.5
geo_consistency_warmup_epochs: 10
cm_loss_weight: 0.2
```

Downstream MLP configs:

```text
down_mlp2.json: 2-layer MLP
down_mlp3.json: 3-layer MLP
hidden_size: 128
act: leaky_relu
```

## Outputs

Pretrained checkpoints:

```text
work/pretrain_models/zinc20m/epoch*.pth
```

Classification fine-tuning outputs:

```text
output/chemrl_graphfilmsenet/finetune_class/<dataset>/<config>/run*/
```

Regression fine-tuning outputs:

```text
output/chemrl_graphfilmsenet/finetune/<dataset>/<config>/run*/
```

Logs:

```text
pretrained_compound/ChemRL/GEM/log/
```

## Common Commands

Pretrain:

```bash
cd pretrained_compound/ChemRL/GEM
bash scripts/pretrain.sh
```

Classification fine-tuning:

```bash
cd pretrained_compound/ChemRL/GEM
DATASETS="bace bbbp tox21" GPU_IDS=0,1 bash scripts/finetune_graphfilmsenet_class.sh
```

Regression fine-tuning:

```bash
cd pretrained_compound/ChemRL/GEM
DATASETS="freesolv esol" GPU_IDS=0,1 bash scripts/finetune_graphfilmsenet_regr.sh
```

Use a specific checkpoint:

```bash
INIT_MODEL=/path/to/epochXX.pth bash scripts/finetune_graphfilmsenet_class.sh
INIT_MODEL=/path/to/epochXX.pth bash scripts/finetune_graphfilmsenet_regr.sh
```

## Notes

- `work/cached_*` contains reusable preprocessed graph caches.
- `work/pretrain_models/zinc20m` contains SenCos-GEM pretrained checkpoints.
- `output` contains downstream fine-tuning results.
- `__pycache__` directories are Python runtime caches and can be regenerated automatically.
