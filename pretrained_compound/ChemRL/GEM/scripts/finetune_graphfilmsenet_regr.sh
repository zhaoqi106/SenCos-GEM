#!/bin/bash
# Attempt to convert line endings to Unix format if running on an environment that might preserve DOS newlines
# This self-modifying part must have Unix line endings itself to work reliably
# You might need to manually run 'dos2unix' on this script once if issues persist

# Enable verbose output for debugging
# set -x

# Get the absolute path of the script itself
script_full_path=$(readlink -f "$0")
# Get the directory where the script is located (e.g., .../GEM/scripts)
script_dir=$(dirname "$script_full_path")
# Get the GEM directory (e.g., .../GEM)
gem_dir=$(dirname "$script_dir")

# Calculate project_root (which is /workspace/geognn) by going up from gem_dir
# gem_dir is /workspace/geognn/pretrained_compound/ChemRL/GEM
# dirname(gem_dir) -> /workspace/geognn/pretrained_compound/ChemRL
# dirname(dirname(gem_dir)) -> /workspace/geognn/pretrained_compound
# dirname(dirname(dirname(gem_dir))) -> /workspace/geognn
project_root=$(dirname "$(dirname "$(dirname "$gem_dir")")")

if [ ! -d "$project_root" ]; then
    echo "Error: Could not find 'geognn' directory at the expected path: $project_root"
    exit 1
fi

# Change to the GEM directory for all relative paths in the script, matching pretrain.sh behavior
cd "$gem_dir"

export PYTHONPATH="$project_root:$PYTHONPATH"

# Temporarily comment out source commands as they might be problematic in sh
# source ~/.bashrc
# source ./scripts/utils.sh

# Check if downstream datasets are present
downstream_data_dir="./chemrl_downstream_datasets"
# if [ ! -d "$downstream_data_dir" ]; then
#     echo "Error: Downstream datasets directory \"$downstream_data_dir\" not found."
#     echo "Please download the datasets as instructed in README.md:"
#     echo "    wget https://baidu-nlp.bj.bcebos.com/PaddleHelix/datasets/compound_datasets/chemrl_downstream_datasets.tgz"
#     echo "    tar xzf chemrl_downstream_datasets.tgz"
#     echo "Please make sure these commands are executed in the current directory: /workspace/pretrained_compound/ChemRL/GEM/"
#     exit 1
# fi

# Datasets to run:
# - default: freesolv
# - override via env: DATASETS="freesolv esol"
# - override via args: bash .../finetune_graphfilmsenet_regr.sh freesolv esol
datasets="${DATASETS:-freesolv}"
if [ "$#" -gt 0 ]; then
	datasets="$*"
fi
compound_encoder_config="model_configs/geognn_l9.json"
# Pretrained encoder weights (optional):
# - override with: INIT_MODEL=/abs/path/to/epochXX.pth
# - or choose a work checkpoint epoch: CKPT_EPOCH=46 (default: 46)
ckpt_epoch="${CKPT_EPOCH:-46}"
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
log_prefix="log/pretrain_graphfilmsenet"
# Run multiple experiments in parallel across multiple GPUs (one process per GPU).
# Usage: GPU_IDS=0,1,2,3 bash scripts/finetune_graphfilmsenet_regr.sh
# Optional:
# - PROC_PER_GPU=4  (default: 4) number of concurrent processes per GPU
# - THREAD_NUM=...  cap total concurrency (default: gpu_num * PROC_PER_GPU)
gpu_ids="${GPU_IDS:-0}"
IFS=',' read -ra GPU_ARR <<< "$gpu_ids"
gpu_num="${#GPU_ARR[@]}"
proc_per_gpu="${PROC_PER_GPU:-4}"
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
	# Treat cache as "ready" if it contains any .npz files, even if .done is missing.
	cache_ready=0
	if [ -d "$cached_data_path" ]; then
		if compgen -G "$cached_data_path/*.npz" > /dev/null; then
			cache_ready=1
		fi
	fi
	# Backward compatibility: also treat .done as ready.
	if [ -f "$cached_done" ]; then
		cache_ready=1
	fi
	if [ "$cache_ready" -ne 1 ]; then
		rm -rf "$cached_data_path"
		mkdir -p "log/$dataset/data_prep_graphfilmsenet" # Ensure log directory exists, nested under dataset
		# Stream to screen while also saving a log file.
		preprocess_num_workers="${PREPROCESS_NUM_WORKERS:-112}"
		preprocess_chunksize="${PREPROCESS_CHUNKSIZE:-128}"
		python -u finetune_graphfilmsenet_regr.py --task=data \
			--preprocess_num_workers="$preprocess_num_workers" --preprocess_chunksize="$preprocess_chunksize" \
			--dataset_name="$dataset" --data_path="$data_path" --cached_data_path="$cached_data_path" \
			--compound_encoder_config="model_configs/geognn_l9.json" --model_config="model_configs/down_mlp2.json" \
			> >(tee "log/$dataset/data_prep_graphfilmsenet/data_prep.txt") 2>&1
		if [ $? -ne 0 ]; then
			echo "Generate data failed for $dataset"
			exit 1
		fi
		touch "$cached_done"
	fi

	model_config_list="model_configs/down_mlp2.json model_configs/down_mlp3.json"
	lrs_list="1e-3,1e-3 1e-3,4e-3 4e-3,4e-3 4e-4,4e-3"
	drop_list="0.2 0.5"
	if [ "$dataset" == "qm8" ]; then
		batch_size=256
	elif [ "$dataset" == "qm9" ]; then
		batch_size=256
	elif [ "$dataset" == "qm7" ]; then
		batch_size=32
	elif [ "$dataset" == "lipophilicity" ]; then
		batch_size=64
	elif [ "$dataset" == "esol" ]; then
		batch_size=32
	elif [ "$dataset" == "freesolv" ]; then
		batch_size=64
	else
		batch_size=32
	fi
	for model_config in $model_config_list; do
		model_name="$(basename "$model_config" .json)"
		for lrs in $lrs_list; do
			lr=$(echo "$lrs" | cut -d',' -f1)
			head_lr=$(echo "$lrs" | cut -d',' -f2)
			for dropout_rate in $drop_list; do
				# IMPORTANT: include model_config in log dir to avoid overwriting logs
				# when running multiple model_config values (e.g., down_mlp2 vs down_mlp3).
				log_params_dir="${model_name}-lr${lr}_${head_lr}-drop${dropout_rate}" # parameter-based directory name
				log_dir="log/$dataset/finetune_graphfilmsenet/$log_params_dir" # Nested under dataset/finetune with parameter directory
				mkdir -p "$log_dir"
				for time in $(seq 1 4); do
					# Assign GPU per job (batch-wait ensures no GPU is double-booked concurrently).
					job_idx="$count"
					gpu_id="${GPU_ARR[$((job_idx % gpu_num))]}"
					log_file="$log_dir/${log_params_dir}_run${time}_gpu${gpu_id}.txt"
					model_dir="$project_root/output/chemrl_graphfilmsenet/finetune/$dataset/$log_params_dir/run${time}_gpu${gpu_id}"
					echo "Streaming to screen and saving to $log_file"
					{
						CUDA_VISIBLE_DEVICES="$gpu_id" python -u finetune_graphfilmsenet_regr.py \
							--batch_size="$batch_size" \
							--max_epoch=100 \
							--dataset_name="$dataset" \
							--data_path="$data_path" \
							--cached_data_path="$cached_data_path" \
							--split_type=scaffold \
							--compound_encoder_config="model_configs/geognn_l9.json" \
							--model_config="$model_config" \
							--init_model="$init_model" \
							--model_dir="$model_dir" \
							--encoder_lr="$lr" \
							--head_lr="$head_lr" \
							--dropout_rate="$dropout_rate" \
							> >(tee "$log_file") 2>&1
						# Aggregate only finished runs' FINAL lines (logs are unique per run).
						# Use a lock to avoid concurrent writers corrupting final_result.
						flock -x "$log_dir/.final_result.lock" bash -c \
							"cat \"$log_dir\"/*.txt 2>/dev/null | grep FINAL | python ana_results.py > \"$log_dir/final_result\""
					} &
					count=$((count+1))
					if [ $((count % thread_num)) -eq 0 ]; then
						wait
					fi
				done
			done
		done
	done
done
wait

