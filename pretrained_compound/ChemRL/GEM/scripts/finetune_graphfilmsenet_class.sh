#!/bin/bash
#
# Finetune GraphFiLM+SENET model for classification datasets.
# - Uses finetune_graphfilmsenet_class.py
# - Supports cache generation (--task data) and parallel sweeps across GPUs
#
# Quick usage:
#   bash scripts/finetune_graphfilmsenet_class.sh
#   GPU_IDS=0,1 PROC_PER_GPU=2 bash scripts/finetune_graphfilmsenet_class.sh
#   DATASETS="bbbp tox21" bash scripts/finetune_graphfilmsenet_class.sh
#   # Use specific conda env (default: mamb2 if exists)
#   CONDA_ENV=mamb2 bash scripts/finetune_graphfilmsenet_class.sh
#
# Optional:
#   PYTHON="conda run -n mamb2 python -u" bash scripts/finetune_graphfilmsenet_class.sh
#   AUX_TARGETS="morgan_fp,maccs_fp,daylight_fg_counts,e3fp" AUX_WEIGHT=0.1 bash scripts/finetune_graphfilmsenet_class.sh

set -euo pipefail

# Get the absolute path of the script itself
script_full_path=$(readlink -f "$0")
# Get the directory where the script is located (e.g., .../GEM/scripts)
script_dir=$(dirname "$script_full_path")
# Get the GEM directory (e.g., .../GEM)
gem_dir=$(dirname "$script_dir")
# Calculate project_root by going up from gem_dir:
# .../GEM -> .../ChemRL -> .../pretrained_compound -> .../<project_root>
project_root=$(dirname "$(dirname "$(dirname "$gem_dir")")")

# Change to the GEM directory for all relative paths in the script
cd "$gem_dir"

# Be safe under "set -u" when PYTHONPATH is unset.
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

# Pick python command:
# - if PYTHON is set, use it (can include args, e.g. 'conda run -n mamb2 python -u')
# - else prefer conda env (default: mamb2) if available
# - else fall back to python3 -u
if [ -n "${PYTHON:-}" ]; then
  # shellcheck disable=SC2206
  py_cmd=($PYTHON)
else
  conda_env="${CONDA_ENV:-mamb2}"
  if command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [ -n "$conda_base" ] && [ -d "$conda_base/envs/$conda_env" ]; then
      # conda run may capture output by default; disable capture so logs stream to tee.
      py_cmd=(conda run --no-capture-output -n "$conda_env" python -u)
    else
      py_cmd=(python3 -u)
    fi
  else
    py_cmd=(python3 -u)
  fi
fi

finetune_py="finetune_graphfilmsenet_class.py"
compound_encoder_config="model_configs/geognn_l9.json"

# Pretrained encoder weights (optional):
# - override with: INIT_MODEL=/abs/path/to/epochXX.pth
# - or choose a work checkpoint epoch: CKPT_EPOCH=50 (default: 50)
ckpt_epoch="${CKPT_EPOCH:-50}"
default_work_ckpt="$project_root/work/pretrain_models/zinc20m/epoch${ckpt_epoch}.pth"
default_local_ckpt="./pretrain_graphfilmsenet_models/zinc/epoch${ckpt_epoch}.pth"
init_model="${INIT_MODEL:-$default_work_ckpt}"
if [ ! -f "$init_model" ]; then
  echo "[warn] init_model not found: $init_model"
  if [ -f "$default_local_ckpt" ]; then
    init_model="$default_local_ckpt"
    echo "[warn] fallback init_model -> $init_model"
  else
    echo "Error: init_model not found. Set INIT_MODEL=/path/to/epochXX.pth (or set CKPT_EPOCH)."
    exit 1
  fi
fi

# Optional aux descriptor reconstruction (default: off)
aux_targets="${AUX_TARGETS:-}"
aux_weight="${AUX_WEIGHT:-0.1}"
# Preprocess parallelism (CPU workers)
preprocess_num_workers="${PREPROCESS_NUM_WORKERS:-112}"
preprocess_chunksize="${PREPROCESS_CHUNKSIZE:-128}"

# Datasets to run:
# - default: bace bbbp clintox sider tox21 toxcast
# - override via env: DATASETS="bace bbbp"
# - override via args: bash scripts/finetune_graphfilmsenet_class.sh bace bbbp
datasets="${DATASETS:-bace bbbp clintox sider tox21 toxcast}"
if [ "$#" -gt 0 ]; then
  datasets="$*"
fi

# Run multiple experiments in parallel across multiple GPUs (one process per GPU).
# Usage: GPU_IDS=0,1,2,3 bash scripts/finetune_graphfilmsenet_class.sh
# Optional:
# - PROC_PER_GPU=2  (default: 2) number of concurrent processes per GPU
# - THREAD_NUM=...  cap total concurrency (default: gpu_num * PROC_PER_GPU)
gpu_ids="${GPU_IDS:-0}"
IFS=',' read -ra GPU_ARR <<< "$gpu_ids"
gpu_num="${#GPU_ARR[@]}"
proc_per_gpu="${PROC_PER_GPU:-2}"
if [ "$proc_per_gpu" -lt 1 ]; then
  echo "Error: PROC_PER_GPU must be >=1 (got $proc_per_gpu)"
  exit 1
fi
max_concurrency=$((gpu_num * proc_per_gpu))
thread_num="${THREAD_NUM:-$max_concurrency}"
if [ "$thread_num" -gt "$max_concurrency" ]; then
  thread_num="$max_concurrency"
fi
if [ "$thread_num" -lt 1 ]; then
  echo "Error: THREAD_NUM must be >=1 (gpu_ids=$gpu_ids)"
  exit 1
fi

count=0
for dataset in $datasets; do
  echo "==> $dataset"

  # Prefer local GEM dataset layout; fallback to repo-level data/chemrl_datasets
  data_path="./chemrl_downstream_datasets/$dataset"
  if [ ! -d "$data_path" ]; then
    fallback_path="$project_root/data/chemrl_datasets/$dataset"
    if [ -d "$fallback_path" ]; then
      echo "[data] fallback data_path -> $fallback_path"
      data_path="$fallback_path"
    else
      echo "Error: dataset path not found:"
      echo "  - $data_path"
      echo "  - $fallback_path"
      echo "Please provide the dataset under one of these paths."
      exit 1
    fi
  fi

  # Use cache under <project_root>/work (shared across scripts/runs)
  cached_data_path="$project_root/work/cached_$dataset"
  cached_done="${cached_data_path}.done"
  cache_ready=0
  if [ -d "$cached_data_path" ]; then
    if compgen -G "$cached_data_path/*.npz" > /dev/null; then
      cache_ready=1
    fi
  fi
  # Only trust ".done" when cache dir still exists (avoid stale .done after manual cleanup)
  if [ -f "$cached_done" ] && [ -d "$cached_data_path" ]; then
    cache_ready=1
  fi

  if [ "$cache_ready" -ne 1 ]; then
    rm -rf "$cached_data_path"
    mkdir -p "log/$dataset/data_prep_graphfilmsenet"
    echo "[data] building cache -> $cached_data_path"
    if [ -n "$aux_targets" ]; then
      "${py_cmd[@]}" "$finetune_py" --task=data \
        --preprocess_num_workers="$preprocess_num_workers" --preprocess_chunksize="$preprocess_chunksize" \
        --dataset_name="$dataset" --data_path="$data_path" \
        --cached_data_path="$cached_data_path" \
        --compound_encoder_config="$compound_encoder_config" \
        --model_config="model_configs/down_mlp2.json" \
        --aux_targets="$aux_targets" \
        2>&1 | tee "log/$dataset/data_prep_graphfilmsenet/data_prep.txt"
    else
      "${py_cmd[@]}" "$finetune_py" --task=data \
        --preprocess_num_workers="$preprocess_num_workers" --preprocess_chunksize="$preprocess_chunksize" \
        --dataset_name="$dataset" --data_path="$data_path" \
        --cached_data_path="$cached_data_path" \
        --compound_encoder_config="$compound_encoder_config" \
        --model_config="model_configs/down_mlp2.json" \
        2>&1 | tee "log/$dataset/data_prep_graphfilmsenet/data_prep.txt"
    fi
    touch "$cached_done"
  fi

  # Sweep configs
  model_config_list="model_configs/down_mlp2.json model_configs/down_mlp3.json"
  # Format: encoder_lr,head_lr
  # Keep the original 3 combos and add two more (to match regr sweep coverage).
  lrs_list="1e-3,1e-3 1e-3,4e-3 4e-3,4e-3 4e-4,4e-3 1e-4,1e-3"
  drop_list="0.2 0.5"

  if [ "$dataset" == "bace" ]; then
    batch_size=64
  elif [ "$dataset" == "bbbp" ] || [ "$dataset" == "clintox" ]; then
    batch_size=32
  elif [ "$dataset" == "tox21" ] || [ "$dataset" == "toxcast" ] || \
     [ "$dataset" == "muv" ] || [ "$dataset" == "pcba" ]; then
    batch_size=512
  elif [ "$dataset" == "hiv" ]; then
    batch_size=128
  else
    batch_size=256
  fi

  for model_config in $model_config_list; do
    model_name="$(basename "$model_config" .json)"
    for lrs in $lrs_list; do
      lr=$(echo "$lrs" | cut -d',' -f1)
      head_lr=$(echo "$lrs" | cut -d',' -f2)
      for dropout_rate in $drop_list; do
        log_params_dir="${model_name}-lr${lr}_${head_lr}-drop${dropout_rate}"
        log_dir="log/$dataset/finetune_graphfilmsenet_class/$log_params_dir"
        mkdir -p "$log_dir"
        for time_run in $(seq 1 4); do
          job_idx="$count"
          gpu_id="${GPU_ARR[$((job_idx % gpu_num))]}"
          log_file="$log_dir/${log_params_dir}_run${time_run}_gpu${gpu_id}.txt"
          model_dir="$project_root/output/chemrl_graphfilmsenet/finetune_class/$dataset/$log_params_dir/run${time_run}_gpu${gpu_id}"

          echo "Streaming to screen and saving to $log_file"
          {
            if [ -n "$aux_targets" ]; then
              CUDA_VISIBLE_DEVICES="$gpu_id" "${py_cmd[@]}" "$finetune_py" \
                --batch_size="$batch_size" \
                --max_epoch=100 \
                --dataset_name="$dataset" \
                --data_path="$data_path" \
                --cached_data_path="$cached_data_path" \
                --split_type=scaffold \
                --compound_encoder_config="$compound_encoder_config" \
                --model_config="$model_config" \
                --init_model="$init_model" \
                --model_dir="$model_dir" \
                --encoder_lr="$lr" \
                --head_lr="$head_lr" \
                --dropout_rate="$dropout_rate" \
                --aux_targets="$aux_targets" \
                --aux_weight="$aux_weight" \
                2>&1 | tee "$log_file"
            else
              CUDA_VISIBLE_DEVICES="$gpu_id" "${py_cmd[@]}" "$finetune_py" \
                --batch_size="$batch_size" \
                --max_epoch=100 \
                --dataset_name="$dataset" \
                --data_path="$data_path" \
                --cached_data_path="$cached_data_path" \
                --split_type=scaffold \
                --compound_encoder_config="$compound_encoder_config" \
                --model_config="$model_config" \
                --init_model="$init_model" \
                --model_dir="$model_dir" \
                --encoder_lr="$lr" \
                --head_lr="$head_lr" \
                --dropout_rate="$dropout_rate" \
                2>&1 | tee "$log_file"
            fi

            # Strict mode: every finished run MUST print FINAL, otherwise fail fast.
            if ! grep -q '^FINAL' "$log_file"; then
              echo "[error] No FINAL line found in log: $log_file" >&2
              exit 1
            fi

            # Aggregate only finished runs' FINAL lines (logs are unique per run).
            # NOTE: ana_results.py depends on numpy, so we run it with the same python env.
            {
              flock -x 200
              shopt -s nullglob
              files=( "$log_dir"/*.txt )
              shopt -u nullglob
              if [ "${#files[@]}" -eq 0 ]; then
                echo "[error] No log files found under $log_dir for aggregation" >&2
                exit 1
              fi
              grep '^FINAL' "${files[@]}" | "${py_cmd[@]}" ana_results.py > "$log_dir/final_result"
            } 200>"$log_dir/.final_result.lock"
          } &

          count=$((count + 1))
          if [ $((count % thread_num)) -eq 0 ]; then
            wait
          fi
        done
      done
    done
  done
done
wait

