#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
study_dir="$PWD"
output_dir="$study_dir"
batch_size=21
if [[ "${1:-}" == "batch24" ]]; then
    output_dir="$study_dir/batch24"
    batch_size=24
fi
vlm_dir="$(realpath ../../..)"
export CUDA_VISIBLE_DEVICES="${NUTRISCAN_SCALE_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export PYTHONPATH="$vlm_dir/ingredient_qwen35/runtime:$vlm_dir${PYTHONPATH:+:$PYTHONPATH}"
py="${NUTRISCAN_PYTHON:-python}"
"$py" "$vlm_dir/direct_qwen35/predict.py" --adapter "$study_dir/../adapter" --manifest "$output_dir/conditions.csv" --image-root /tmp/nutriscan_three_domain/scale_occlusion_images --output "$output_dir/predictions.jsonl" --replicas 1 --batch-size "$batch_size" --max-new-tokens 192
