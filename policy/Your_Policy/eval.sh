#!/bin/bash

set -euo pipefail

policy_name=Your_Policy
task_name=${1}
task_config=${2}
ckpt_setting=${3}
seed=${4}
gpu_id=${5}
checkpoint_path=${6}
dataset_repo_id=${7:-robotwin/click_bell_aloha-agilex_clean_50}
dataset_root=${8:-../../data/lerobot/robotwin/click_bell_aloha-agilex_clean_50}
policy_device=${9:-cuda}
rename_map=${10:-'{"observation.images.front_camera_rgb":"observation.images.camera1","observation.images.head_camera_rgb":"observation.images.camera2","observation.images.left_camera_rgb":"observation.images.camera3"}'}
use_amp=${11:-True}
strict_action_dim=${12:-True}

if [[ -z "${checkpoint_path}" ]]; then
  echo "Usage:"
  echo "  bash eval.sh <task_name> <task_config> <ckpt_setting> <seed> <gpu_id> <checkpoint_path> [dataset_repo_id] [dataset_root] [policy_device] [rename_map] [use_amp] [strict_action_dim]"
  exit 2
fi

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

cd ../.. # move to root

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --ckpt_setting ${ckpt_setting} \
    --seed ${seed} \
    --policy_name ${policy_name} \
    --checkpoint_path "${checkpoint_path}" \
    --dataset_repo_id "${dataset_repo_id}" \
    --dataset_root "${dataset_root}" \
    --policy_device "${policy_device}" \
    --rename_map "${rename_map}" \
    --use_amp "${use_amp}" \
    --strict_action_dim "${strict_action_dim}"
