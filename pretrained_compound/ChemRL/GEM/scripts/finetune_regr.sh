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

datasets="freesolv" #qm9
compound_encoder_config="model_configs/geognn_l8.json"
# init_model="./pretrain_models-chemrl_gem/regr.pdparams"
init_model="./pretrain_models/zinc/epoch26.pth"
log_prefix="log/pretrain"
thread_num=4
count=0
for dataset in $datasets; do
	echo "==> $dataset"
	data_path="./chemrl_downstream_datasets/$dataset"
	cached_data_path="./cached_data/$dataset"
	if [ ! -f "$cached_data_path.done" ]; then
		rm -rf "$cached_data_path"
		mkdir -p "log/$dataset/data_prep" # Ensure log directory exists, nested under dataset
		python -u finetune_regr.py --task=data --num_workers=10 --dataset_name="$dataset" --data_path="./chemrl_downstream_datasets/$dataset" --cached_data_path="./cached_data/$dataset" --compound_encoder_config="model_configs/geognn_l8.json" --model_config="model_configs/down_mlp2.json" > "log/$dataset/data_prep/data_prep.txt" 2>&1
		if [ $? -ne 0 ]; then
			echo "Generate data failed for $dataset"
			exit 1
		fi
		touch "$cached_data_path.done"
	fi

	model_config_list="model_configs/down_mlp2.json model_configs/down_mlp3.json"
	lrs_list="1e-3,1e-3 1e-3,4e-3 4e-3,4e-3 4e-4,4e-3"
	drop_list="0.1 0.2"
	if [ "$dataset" == "qm8" ] || [ "$dataset" == "qm9" ]; then
		batch_size=256
	elif [ "$dataset" == "freesolv" ]; then
		batch_size=30
	else
		batch_size=32
	fi
	for model_config in $model_config_list; do
		for lrs in $lrs_list; do
			lr=$(echo "$lrs" | cut -d',' -f1)
			head_lr=$(echo "$lrs" | cut -d',' -f2)
			for dropout_rate in $drop_list; do
				log_params_dir="lr${lr}_${head_lr}-drop${dropout_rate}" # New variable for parameter-based directory name
				log_dir="log/$dataset/finetune/$log_params_dir" # Changed log_dir to be nested under dataset/finetune with parameter directory
				log_file="$log_dir/$log_params_dir.txt" # Changed log_file to match the directory name
				echo "Outputs redirected to $log_file"
				mkdir -p "$log_dir"
				for time in $(seq 1 4); do
					{
						CUDA_VISIBLE_DEVICES=0 python -u finetune_regr.py --batch_size="$batch_size" --max_epoch=100 --dataset_name="$dataset" --data_path="./chemrl_downstream_datasets/$dataset" --cached_data_path="./cached_data/$dataset" --split_type=scaffold --compound_encoder_config="model_configs/geognn_l8.json" --model_config="$model_config" --init_model="$init_model" --model_dir="$project_root/output/chemrl_gem/finetune/$dataset" --encoder_lr="$lr" --head_lr="$head_lr" --dropout_rate="$dropout_rate" > "$log_file" 2>&1
						cat "$log_dir"/* | grep FINAL | python ana_results.py > "$log_dir/final_result"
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

