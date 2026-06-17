#!/bin/bash
#
# Sweep pretrained checkpoints on classification datasets with fixed downstream
# hyperparameters, then rank checkpoints by downstream test AUC.
#
# Typical usage:
#   bash scripts/sweep_class_ckpt_testauc.sh
#   GPU_IDS=0,1,2,3 PROC_PER_GPU=4 RUN_TAG=my_sweep bash scripts/sweep_class_ckpt_testauc.sh
#   DATASETS="bace bbbp tox21" EPOCH_MIN=0 EPOCH_MAX=35 bash scripts/sweep_class_ckpt_testauc.sh
#   EPOCH_LIST="22 102 30" CHECKPOINT_DIR=/abs/path/to/weights bash scripts/sweep_class_ckpt_testauc.sh
#   RUNS_PER_CKPT=4 GPU_IDS=0,1,2,3,4,5,6,7 PROC_PER_GPU=4 bash scripts/sweep_class_ckpt_testauc.sh
#
# Outputs:
#   log/class_ckpt_sweep_testauc/<RUN_TAG>/
#     overall_mean_test_auc.tsv
#     overall_mean_test_auc_detail.tsv
#     <dataset>/sorted_by_test_auc.tsv
# Notes:
#   - Default is one run per checkpoint/dataset. Set RUNS_PER_CKPT=4 for four repeats.
#   - Reusing the same RUN_TAG is blocked by default to avoid mixing old logs.
#

set -euo pipefail

script_full_path=$(readlink -f "$0")
script_dir=$(dirname "$script_full_path")
gem_dir=$(dirname "$script_dir")
project_root=$(dirname "$(dirname "$(dirname "$gem_dir")")")
cd "$gem_dir"

export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

if [ -n "${PYTHON:-}" ]; then
  # shellcheck disable=SC2206
  py_cmd=($PYTHON)
else
  conda_env="${CONDA_ENV:-mamb2}"
  if command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [ -n "$conda_base" ] && [ -d "$conda_base/envs/$conda_env" ]; then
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

checkpoint_dir="${CHECKPOINT_DIR:-$project_root/work/pretrain_models/zinc20m}"
if [ ! -d "$checkpoint_dir" ]; then
  echo "Error: CHECKPOINT_DIR does not exist: $checkpoint_dir"
  exit 1
fi

checkpoint_dir_base="$(basename "$checkpoint_dir")"
run_tag="${RUN_TAG:-${checkpoint_dir_base}_$(date +%Y%m%d_%H%M%S)}"
sweep_log_root="log/class_ckpt_sweep_testauc/$run_tag"
sweep_model_root="$project_root/output/class_ckpt_sweep_testauc/$run_tag"
allow_existing_run="${ALLOW_EXISTING_RUN:-0}"
if [ -d "$sweep_log_root" ]; then
  shopt -s nullglob dotglob
  existing_log_files=( "$sweep_log_root"/* )
  shopt -u nullglob dotglob
  if [ "${#existing_log_files[@]}" -gt 0 ] && [ "$allow_existing_run" != "1" ]; then
    echo "Error: RUN_TAG already has existing logs: $sweep_log_root"
    echo "Use a new RUN_TAG or set ALLOW_EXISTING_RUN=1 if you intentionally want to reuse it."
    exit 1
  fi
fi
mkdir -p "$sweep_log_root" "$sweep_model_root"

datasets="${DATASETS:-bace bbbp tox21}"
split_type="${SPLIT_TYPE:-scaffold}"
max_epoch="${MAX_EPOCH:-100}"
num_workers="${NUM_WORKERS:-2}"
preprocess_num_workers="${PREPROCESS_NUM_WORKERS:-112}"
preprocess_chunksize="${PREPROCESS_CHUNKSIZE:-128}"
runs_per_ckpt="${RUNS_PER_CKPT:-1}"
if [ "$runs_per_ckpt" -lt 1 ]; then
  echo "Error: RUNS_PER_CKPT must be >= 1 (got $runs_per_ckpt)"
  exit 1
fi

epoch_min="${EPOCH_MIN:-}"
epoch_max="${EPOCH_MAX:-}"
epoch_list_raw="${EPOCH_LIST:-}"

gpu_ids="${GPU_IDS:-0}"
IFS=',' read -ra GPU_ARR <<< "$gpu_ids"
gpu_num="${#GPU_ARR[@]}"
if [ "$gpu_num" -lt 1 ]; then
  echo "Error: no GPUs parsed from GPU_IDS=$gpu_ids"
  exit 1
fi

proc_per_gpu="${PROC_PER_GPU:-2}"
if [ "$proc_per_gpu" -lt 1 ]; then
  echo "Error: PROC_PER_GPU must be >= 1 (got $proc_per_gpu)"
  exit 1
fi

slot_gpu_arr=()
for ((slot_round=0; slot_round<proc_per_gpu; slot_round++)); do
  for gpu_id in "${GPU_ARR[@]}"; do
    slot_gpu_arr+=("$gpu_id")
  done
done
max_concurrency="${#slot_gpu_arr[@]}"

thread_num="${THREAD_NUM:-$max_concurrency}"
if [ "$thread_num" -lt 1 ]; then
  echo "Error: THREAD_NUM must be >= 1 (got $thread_num)"
  exit 1
fi
if [ "$thread_num" -gt "$max_concurrency" ]; then
  thread_num="$max_concurrency"
fi
slot_gpu_arr=( "${slot_gpu_arr[@]:0:$thread_num}" )

extra_args="${EXTRA_ARGS:-}"
if [ -n "$extra_args" ]; then
  # shellcheck disable=SC2206
  extra_arg_arr=($extra_args)
else
  extra_arg_arr=()
fi

# Optional per-run overrides. When unset, dataset defaults are used.
override_batch_size="${OVERRIDE_BATCH_SIZE:-}"
override_model_config="${OVERRIDE_MODEL_CONFIG:-}"
override_encoder_lr="${OVERRIDE_ENCODER_LR:-}"
override_head_lr="${OVERRIDE_HEAD_LR:-}"
override_dropout_rate="${OVERRIDE_DROPOUT_RATE:-}"

if [ -n "$override_model_config" ] && [ ! -f "$override_model_config" ]; then
  echo "Error: OVERRIDE_MODEL_CONFIG does not exist: $override_model_config"
  exit 1
fi

declare -A wanted_epochs=()
if [ -n "$epoch_list_raw" ]; then
  epoch_list_clean="${epoch_list_raw//,/ }"
  for ep in $epoch_list_clean; do
    wanted_epochs["$ep"]=1
  done
fi

declare -A DATA_PATHS=()
declare -A CACHED_PATHS=()

resolve_dataset_paths() {
  local dataset="$1"
  local data_path="./chemrl_downstream_datasets/$dataset"
  if [ ! -d "$data_path" ]; then
    local fallback_path="$project_root/data/chemrl_datasets/$dataset"
    if [ -d "$fallback_path" ]; then
      data_path="$fallback_path"
    else
      echo "Error: dataset path not found for $dataset"
      echo "  tried: ./chemrl_downstream_datasets/$dataset"
      echo "  tried: $fallback_path"
      exit 1
    fi
  fi
  DATA_PATHS["$dataset"]="$data_path"
  CACHED_PATHS["$dataset"]="$project_root/work/cached_$dataset"
}

ensure_cache() {
  local dataset="$1"
  local data_path="${DATA_PATHS[$dataset]}"
  local cached_data_path="${CACHED_PATHS[$dataset]}"
  local cached_done="${cached_data_path}.done"
  local cache_ready=0

  if [ -d "$cached_data_path" ] && compgen -G "$cached_data_path/*.npz" > /dev/null; then
    cache_ready=1
  fi
  if [ -f "$cached_done" ] && [ -d "$cached_data_path" ]; then
    cache_ready=1
  fi

  if [ "$cache_ready" -eq 1 ]; then
    echo "[cache] ready $dataset -> $cached_data_path"
    return
  fi

  echo "[cache] building $dataset -> $cached_data_path"
  rm -rf "$cached_data_path"
  mkdir -p "$sweep_log_root/$dataset/data_prep"
  "${py_cmd[@]}" "$finetune_py" --task=data \
    --preprocess_num_workers="$preprocess_num_workers" \
    --preprocess_chunksize="$preprocess_chunksize" \
    --dataset_name="$dataset" \
    --data_path="$data_path" \
    --cached_data_path="$cached_data_path" \
    --compound_encoder_config="$compound_encoder_config" \
    --model_config="model_configs/down_mlp2.json" \
    "${extra_arg_arr[@]}" \
    2>&1 | tee "$sweep_log_root/$dataset/data_prep/data_prep.txt"
  touch "$cached_done"
}

set_dataset_hparams() {
  local dataset="$1"
  case "$dataset" in
    bace|bbbp|clintox|sider|muv|pcba)
      batch_size="32"
      model_config="model_configs/down_mlp3.json"
      encoder_lr="1e-3"
      head_lr="4e-3"
      dropout_rate="0.5"
      ;;
    hiv)
      batch_size="32"
      model_config="model_configs/down_mlp2.json"
      encoder_lr="1e-3"
      head_lr="1e-3"
      dropout_rate="0.5"
      ;;
    tox21|toxcast)
      batch_size="128"
      model_config="model_configs/down_mlp2.json"
      encoder_lr="1e-3"
      head_lr="1e-3"
      dropout_rate="0.5"
      ;;
    *)
      batch_size="32"
      model_config="model_configs/down_mlp3.json"
      encoder_lr="1e-3"
      head_lr="4e-3"
      dropout_rate="0.5"
      ;;
  esac

  if [ -n "$override_batch_size" ]; then
    batch_size="$override_batch_size"
  fi
  if [ -n "$override_model_config" ]; then
    model_config="$override_model_config"
  fi
  if [ -n "$override_encoder_lr" ]; then
    encoder_lr="$override_encoder_lr"
  fi
  if [ -n "$override_head_lr" ]; then
    head_lr="$override_head_lr"
  fi
  if [ -n "$override_dropout_rate" ]; then
    dropout_rate="$override_dropout_rate"
  fi
}

wait_for_wave() {
  local pid
  local rc=0
  if [ "${#wave_pids[@]}" -eq 0 ]; then
    return 0
  fi
  for pid in "${wave_pids[@]}"; do
    if ! wait "$pid"; then
      rc=1
    fi
  done
  wave_pids=()
  if [ "$rc" -ne 0 ]; then
    echo "[error] one or more jobs in the current wave failed" >&2
    exit "$rc"
  fi
}

for dataset in $datasets; do
  resolve_dataset_paths "$dataset"
  ensure_cache "$dataset"
done

shopt -s nullglob
ckpt_candidates=( "$checkpoint_dir"/epoch*.pth )
shopt -u nullglob
if [ "${#ckpt_candidates[@]}" -eq 0 ]; then
  echo "Error: no checkpoint files matched $checkpoint_dir/epoch*.pth"
  exit 1
fi

mapfile -t sorted_candidates < <(printf '%s\n' "${ckpt_candidates[@]}" | sort -V)
ckpt_files=()
for fp in "${sorted_candidates[@]}"; do
  bn="$(basename "$fp")"
  if [[ ! "$bn" =~ ^epoch([0-9]+)\.pth$ ]]; then
    continue
  fi
  ep="${BASH_REMATCH[1]}"
  if [ -n "$epoch_list_raw" ] && [ -z "${wanted_epochs[$ep]+x}" ]; then
    continue
  fi
  if [ -n "$epoch_min" ] && [ "$ep" -lt "$epoch_min" ]; then
    continue
  fi
  if [ -n "$epoch_max" ] && [ "$ep" -gt "$epoch_max" ]; then
    continue
  fi
  ckpt_files+=("$fp")
done

if [ "${#ckpt_files[@]}" -eq 0 ]; then
  echo "Error: no checkpoints left after filtering."
  exit 1
fi

dataset_count=0
for _dataset in $datasets; do
  dataset_count=$((dataset_count + 1))
done
total_jobs=$(( ${#ckpt_files[@]} * dataset_count * runs_per_ckpt ))

echo "[plan] run_tag=$run_tag"
echo "[plan] checkpoint_dir=$checkpoint_dir"
echo "[plan] checkpoints=${#ckpt_files[@]} datasets=$dataset_count runs_per_ckpt=$runs_per_ckpt total_jobs=$total_jobs"
echo "[plan] gpu_ids=$gpu_ids proc_per_gpu=$proc_per_gpu thread_num=$thread_num"
if [ -n "$override_batch_size" ] || [ -n "$override_model_config" ] || [ -n "$override_encoder_lr" ] || [ -n "$override_head_lr" ] || [ -n "$override_dropout_rate" ]; then
  echo "[plan] overrides batch_size=${override_batch_size:-<dataset-default>} model_config=${override_model_config:-<dataset-default>} encoder_lr=${override_encoder_lr:-<dataset-default>} head_lr=${override_head_lr:-<dataset-default>} dropout_rate=${override_dropout_rate:-<dataset-default>}"
fi

for dataset in $datasets; do
  set_dataset_hparams "$dataset"
  data_path="${DATA_PATHS[$dataset]}"
  cached_data_path="${CACHED_PATHS[$dataset]}"
  job_count=0
  wave_pids=()

  echo "[dataset] start $dataset checkpoints=${#ckpt_files[@]} runs_per_ckpt=$runs_per_ckpt"
  for ckpt_path in "${ckpt_files[@]}"; do
    epoch_name="$(basename "$ckpt_path" .pth)"
    for run_id in $(seq 1 "$runs_per_ckpt"); do
      slot_idx=$((job_count % thread_num))
      gpu_id="${slot_gpu_arr[$slot_idx]}"
      log_dir="$sweep_log_root/$dataset"
      mkdir -p "$log_dir"
      log_file="$log_dir/${dataset}_${epoch_name}_run${run_id}_gpu${gpu_id}.txt"
      model_dir="$sweep_model_root/$dataset/$epoch_name/run${run_id}_gpu${gpu_id}"
      mkdir -p "$model_dir"

      echo "[run] $dataset $epoch_name run=$run_id gpu=$gpu_id model=$(basename "$model_config" .json) bs=$batch_size lr=$encoder_lr/$head_lr drop=$dropout_rate"
      (
        export CUDA_VISIBLE_DEVICES="$gpu_id"
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
        export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
        export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
        export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

        "${py_cmd[@]}" "$finetune_py" \
          --batch_size="$batch_size" \
          --num_workers="$num_workers" \
          --max_epoch="$max_epoch" \
          --dataset_name="$dataset" \
          --data_path="$data_path" \
          --cached_data_path="$cached_data_path" \
          --split_type="$split_type" \
          --compound_encoder_config="$compound_encoder_config" \
          --model_config="$model_config" \
          --init_model="$ckpt_path" \
          --model_dir="$model_dir" \
          --encoder_lr="$encoder_lr" \
          --head_lr="$head_lr" \
          --dropout_rate="$dropout_rate" \
          "${extra_arg_arr[@]}" \
          2>&1 | tee "$log_file"

        if ! grep -q '^FINAL' "$log_file"; then
          echo "[error] No FINAL line found in log: $log_file" >&2
          exit 1
        fi
      ) &
      wave_pids+=("$!")
      job_count=$((job_count + 1))

      if [ "${#wave_pids[@]}" -ge "$thread_num" ]; then
        wait_for_wave
      fi
    done
  done
  wait_for_wave
  echo "[dataset] finished $dataset"
done

echo "[summary] aggregating sweep results under $sweep_log_root"
SWEEP_LOG_ROOT="$sweep_log_root" SWEEP_DATASETS="$datasets" RUNS_PER_CKPT="$runs_per_ckpt" "${py_cmd[@]}" - <<'PY'
import csv
import os
import re
import statistics
from pathlib import Path

log_root = Path(os.environ["SWEEP_LOG_ROOT"])
datasets = os.environ["SWEEP_DATASETS"].split()
runs_per_ckpt = int(os.environ["RUNS_PER_CKPT"])
epoch_pat = re.compile(r"(epoch\d+)")

dataset_rows = {}

for dataset in datasets:
    ds_dir = log_root / dataset
    if not ds_dir.exists():
        raise FileNotFoundError(f"Missing dataset log dir: {ds_dir}")

    grouped = {}
    for log_file in sorted(ds_dir.glob("*.txt")):
        text = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        metrics = {}
        meta = {}
        for line in text:
            if not line.startswith("FINAL\t"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            cur_meta = {}
            for item in parts[1:-1]:
                if ":" not in item:
                    continue
                k, v = item.split(":", 1)
                cur_meta[k] = v
            metric = cur_meta.get("metric")
            if metric is None:
                continue
            value = float(parts[-1])
            metrics[metric] = value
            meta.update(cur_meta)

        if "test_auc" not in metrics:
            raise RuntimeError(f"No FINAL test_auc found in {log_file}")

        match = epoch_pat.search(log_file.name)
        if match is None:
            raise RuntimeError(f"Cannot parse epoch name from log filename: {log_file.name}")
        epoch_name = match.group(1)
        grouped.setdefault(epoch_name, []).append(
            {
                "epoch_name": epoch_name,
                "test_auc": metrics.get("test_auc", float("nan")),
                "max_valid_auc": metrics.get("max_valid_auc", float("nan")),
                "max_test_auc": metrics.get("max_test_auc", float("nan")),
                "model_config": meta.get("model_config", ""),
                "batch_size": meta.get("batch_size", ""),
                "dropout_rate": meta.get("dropout_rate", ""),
                "encoder_lr": meta.get("encoder_lr", ""),
                "head_lr": meta.get("head_lr", ""),
            }
        )

    rows = []
    for epoch_name, recs in grouped.items():
        if len(recs) != runs_per_ckpt:
            raise RuntimeError(
                f"{dataset} {epoch_name}: expected {runs_per_ckpt} runs, found {len(recs)} logs"
            )
        ref = recs[0]
        test_vals = [r["test_auc"] for r in recs]
        max_valid_vals = [r["max_valid_auc"] for r in recs]
        max_test_vals = [r["max_test_auc"] for r in recs]
        rows.append(
            {
                "epoch_name": epoch_name,
                "test_auc": sum(test_vals) / len(test_vals),
                "test_auc_std": statistics.pstdev(test_vals) if len(test_vals) > 1 else 0.0,
                "max_valid_auc": sum(max_valid_vals) / len(max_valid_vals),
                "max_valid_auc_std": statistics.pstdev(max_valid_vals) if len(max_valid_vals) > 1 else 0.0,
                "max_test_auc": sum(max_test_vals) / len(max_test_vals),
                "max_test_auc_std": statistics.pstdev(max_test_vals) if len(max_test_vals) > 1 else 0.0,
                "model_config": ref["model_config"],
                "batch_size": ref["batch_size"],
                "dropout_rate": ref["dropout_rate"],
                "encoder_lr": ref["encoder_lr"],
                "head_lr": ref["head_lr"],
                "n_runs": len(recs),
                "log_dir": str(ds_dir.resolve()),
            }
        )

    rows.sort(key=lambda x: (-x["test_auc"], x["epoch_name"]))
    out_path = ds_dir / "sorted_by_test_auc.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "rank",
                "epoch_name",
                "test_auc",
                "test_auc_std",
                "max_valid_auc",
                "max_valid_auc_std",
                "max_test_auc",
                "max_test_auc_std",
                "n_runs",
                "model_config",
                "batch_size",
                "dropout_rate",
                "encoder_lr",
                "head_lr",
                "log_dir",
            ]
        )
        for rank, row in enumerate(rows, start=1):
            writer.writerow(
                [
                    rank,
                    row["epoch_name"],
                    f'{row["test_auc"]:.10f}',
                    f'{row["test_auc_std"]:.10f}',
                    f'{row["max_valid_auc"]:.10f}',
                    f'{row["max_valid_auc_std"]:.10f}',
                    f'{row["max_test_auc"]:.10f}',
                    f'{row["max_test_auc_std"]:.10f}',
                    row["n_runs"],
                    row["model_config"],
                    row["batch_size"],
                    row["dropout_rate"],
                    row["encoder_lr"],
                    row["head_lr"],
                    row["log_dir"],
                ]
            )
    dataset_rows[dataset] = rows

if not dataset_rows:
    raise RuntimeError("No dataset results found to aggregate.")

common_epochs = None
for dataset, rows in dataset_rows.items():
    epoch_names = {row["epoch_name"] for row in rows}
    common_epochs = epoch_names if common_epochs is None else (common_epochs & epoch_names)

if not common_epochs:
    raise RuntimeError("No common checkpoints found across datasets.")

rank_maps = {
    dataset: {row["epoch_name"]: rank for rank, row in enumerate(rows, start=1)}
    for dataset, rows in dataset_rows.items()
}
value_maps = {
    dataset: {row["epoch_name"]: row for row in rows}
    for dataset, rows in dataset_rows.items()
}

overall_rows = []
for epoch_name in sorted(common_epochs, key=lambda x: int(x.replace("epoch", ""))):
    per_dataset = [value_maps[dataset][epoch_name]["test_auc"] for dataset in datasets]
    mean_test_auc = sum(per_dataset) / len(per_dataset)
    mean_rank = sum(rank_maps[dataset][epoch_name] for dataset in datasets) / len(datasets)
    row = {
        "epoch_name": epoch_name,
        "mean_test_auc": mean_test_auc,
        "mean_rank": mean_rank,
    }
    for dataset in datasets:
        row[f"{dataset}_test_auc"] = value_maps[dataset][epoch_name]["test_auc"]
        row[f"{dataset}_rank"] = rank_maps[dataset][epoch_name]
    overall_rows.append(row)

overall_rows.sort(key=lambda x: (-x["mean_test_auc"], x["epoch_name"]))

overall_simple = log_root / "overall_mean_test_auc.tsv"
with overall_simple.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["rank", "epoch_name", "mean_test_auc"])
    for rank, row in enumerate(overall_rows, start=1):
        writer.writerow([rank, row["epoch_name"], f'{row["mean_test_auc"]:.10f}'])

overall_detail = log_root / "overall_mean_test_auc_detail.tsv"
detail_header = ["rank", "epoch_name", "mean_test_auc", "mean_rank"]
for dataset in datasets:
    detail_header.extend([f"{dataset}_test_auc", f"{dataset}_rank"])

with overall_detail.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(detail_header)
    for rank, row in enumerate(overall_rows, start=1):
        out = [rank, row["epoch_name"], f'{row["mean_test_auc"]:.10f}', f'{row["mean_rank"]:.6f}']
        for dataset in datasets:
            out.extend([f'{row[f"{dataset}_test_auc"]:.10f}', row[f"{dataset}_rank"]])
        writer.writerow(out)

best = overall_rows[0]
print(f'[best] overall {best["epoch_name"]} mean_test_auc={best["mean_test_auc"]:.10f}')
for dataset in datasets:
    ds_best = dataset_rows[dataset][0]
    print(f'[best] {dataset} {ds_best["epoch_name"]} test_auc={ds_best["test_auc"]:.10f}')
print(f'[summary] wrote {overall_simple}')
print(f'[summary] wrote {overall_detail}')
for dataset in datasets:
    print(f'[summary] wrote {log_root / dataset / "sorted_by_test_auc.tsv"}')
PY

echo "[done] checkpoint sweep finished -> $sweep_log_root"
