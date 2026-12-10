#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
joint_root="$PWD"
vlm_root="$(realpath ../..)"
export CUDA_VISIBLE_DEVICES="${NUTRISCAN_EXTRA_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
export PYTHONPATH="$vlm_root/ingredient_qwen35/runtime:$vlm_root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
py="${NUTRISCAN_PYTHON:-python}"
exec 9>extra_run.lock
flock 9
if [[ -e extra_verified.json ]]; then
  "$py" check_extra.py
  exit
fi
"$py" evaluate_joint.py prepare
"$py" "$vlm_root/external_holdout/direct9b_zero/predict.py" --manifest "$joint_root/../manifests/test_dfood_extra.csv" --image-root "$joint_root/test_images" --output "$joint_root/extra_zeroshot.jsonl" --replicas "${NUTRISCAN_EXTRA_REPLICAS:-4}" --batch-size 24 --max-new-tokens 192
"$py" "$vlm_root/direct_qwen35/predict.py" --adapter "$vlm_root/direct_qwen35/adapters/nutrition_lora" --manifest "$joint_root/../manifests/test_dfood_extra.csv" --image-root "$joint_root/test_images" --output "$joint_root/extra_nutrition_lora.jsonl" --replicas "${NUTRISCAN_EXTRA_REPLICAS:-4}" --batch-size 24 --max-new-tokens 192
"$py" check_extra.py
