#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
joint_root="$PWD"
vlm_root="$(realpath ../..)"
export CUDA_VISIBLE_DEVICES="${NUTRISCAN_JOINT_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
export PYTHONPATH="$vlm_root/ingredient_qwen35/runtime:$vlm_root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
py="${NUTRISCAN_PYTHON:-python}"
if [[ ! -e training/completed.json ]]; then
  "$py" -m torch.distributed.run --standalone --nproc_per_node=4 train_joint.py
fi
"$py" evaluate_joint.py prepare
"$py" "$vlm_root/direct_qwen35/predict.py" --adapter "$joint_root/adapter" --manifest "$joint_root/../manifests/test_extended.csv" --image-root "$joint_root/test_images" --output "$joint_root/predictions.jsonl" --replicas 4 --batch-size 24 --max-new-tokens 192
"$py" evaluate_joint.py score
bash "$joint_root/run_extra.sh"
