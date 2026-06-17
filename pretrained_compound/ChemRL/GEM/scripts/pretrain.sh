#!/bin/bash
set -euo pipefail

script_full_path=$(readlink -f "$0")
script_dir=$(dirname "$script_full_path")
gem_dir=$(dirname "$script_dir")
project_root=$(dirname "$(dirname "$(dirname "$gem_dir")")")

cd "$gem_dir"
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

# Default: full ZINC20M distributed GeoGNN/GEM pretraining.
# Override any value via env, e.g. GPU_IDS=0,1 MAX_EPOCH=50 bash scripts/pretrain.sh
gpu_ids="${GPU_IDS:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPU_ARR <<< "$gpu_ids"
nproc_per_node="${NPROC_PER_NODE:-${#GPU_ARR[@]}}"

export CUDA_VISIBLE_DEVICES="$gpu_ids"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

dataset="${DATASET:-zinc}"
data_path="${DATA_PATH:-$project_root/data/zinc20m_smiles}"
cached_data_path="${CACHED_DATA_PATH:-$project_root/work/cached_zinc20m_geopred_uncompressed}"
compound_encoder_config="${COMPOUND_ENCODER_CONFIG:-$gem_dir/model_configs/geognn_l9.json}"
model_config="${MODEL_CONFIG:-$gem_dir/model_configs/pretrain_gem.json}"
model_dir="${MODEL_DIR:-$project_root/work/pretrain_models/zinc20m}"

batch_size="${BATCH_SIZE:-512}"
num_workers="${NUM_WORKERS:-8}"
load_num_workers="${LOAD_NUM_WORKERS:-0}"
max_epoch="${MAX_EPOCH:-300}"
lr="${LR:-1e-3}"
dropout_rate="${DROPOUT_RATE:-0.2}"
test_ratio="${TEST_RATIO:-0.1}"

mkdir -p log "$model_dir"

TF32_FLAG=""
if [ "${TF32:-0}" = "1" ]; then
    TF32_FLAG="--tf32"
fi

torchrun --standalone --nproc_per_node="$nproc_per_node" "$gem_dir/pretrain.py" \
    --distributed \
    --task train \
    --dataset "$dataset" \
    --data_path "$data_path" \
    --cached_data_path "$cached_data_path" \
    --compound_encoder_config "$compound_encoder_config" \
    --model_config "$model_config" \
    --model_dir "$model_dir" \
    --batch_size "$batch_size" \
    --num_workers "$num_workers" \
    --load_num_workers "$load_num_workers" \
    --max_epoch "$max_epoch" \
    --lr "$lr" \
    --dropout_rate "$dropout_rate" \
    --test_ratio "$test_ratio" \
    $TF32_FLAG \
    > log/pretrain-zinc20m.txt 2>&1
