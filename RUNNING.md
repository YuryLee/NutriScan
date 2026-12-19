# 运行 NutriScan 实验

> 第 1、2 节也用于本版的依赖与数据准备。后续六种方法为早期对照。本版验证集选轮、中餐秤屏遮挡与拓展实验见[当前实验运行说明](cafe_study/HOLDOUT.md)。旧版合并选轮实验作为[历史记录](cafe_study/README.md)保留。

命令默认从仓库根目录执行。只查看结果可以直接打开 [本版三域指标 CSV](cafe_study/holdout_results/matched.csv)，无需安装模型环境。

## 环境和权重

整盘 Qwen 实验使用 Linux、Python 3.10、PyTorch 2.10.0（CUDA 12.8）、torchvision 0.25.0、Transformers 5.3.0 和 PEFT 0.18.1。9B 训练使用 BF16 与 flash-linear-attention。先在独立 Python 环境中安装依赖，然后下载所选模型。作者基线推理支持 CPU。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-qwen.txt

git clone https://github.com/Abdelrahman773/AI-food-image-analyzer- NutriScan_baseline/reference/upstream
git -C NutriScan_baseline/reference/upstream checkout --detach da81803d735b32a5f24c89aaa14823432a71c700
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir NutriScan_VLM/ingredient_qwen35/base_model
```

基线推理读取发布的回归权重和训练用标准化参数，并校验权重 SHA-256。3B 实验使用 Qwen/Qwen2.5-VL-3B-Instruct，默认放在 `NutriScan_VLM/models/Qwen2.5-VL-3B-Instruct/`，也可设置 `NUTRISCAN_QWEN3B`。[ResNet 文件指纹](NutriScan_baseline/reference/upstream_manifest.json) · [9B 版本与文件指纹](NutriScan_VLM/ingredient_qwen35/source_manifest.json)

## 生成数据清单

1. 运行下载脚本获取官方 Nutrition5k 元数据、划分及俯拍 RGB。另从 Kaggle v6 取根目录的 `dish_nutrition_values.csv`，保留原始行序，保存为 `NutriScan_baseline/reference/kaggle_v6_dish_nutrition_values.csv`。仓库附 v6 图号索引和官方俯拍对象校验索引。[Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) · [Kaggle v6](https://www.kaggle.com/datasets/gillesokhin/nutrition5k-dataset/versions/6)
2. 从 DFood-TJ v3 获取 `DFoodTJ-F-Nutr.zip` 并放到 `NutriScan_VLM/chinese_external/source/`。分割路线还需要同一发布中的营养密度表 `DFoodTJ-Nutr.zip`，放在 `NutriScan_VLM/three_domain_study/seg_weight/`。保留压缩包内部结构。[DFood-TJ 数据发布](https://doi.org/10.57760/sciencedb.28012)

```bash
B=NutriScan_baseline
V=NutriScan_VLM
S=$V/three_domain_study
python "$B/scripts/download_data.py"
python "$B/reference/audit_batch_overlap.py" > "$B/reference/training_batch_overlap.json"
python "$B/reference/reconstruct_author_split.py"
python "$V/external_holdout/prepare_manifest.py"
python "$V/external_holdout/audit_dataset.py"

python "$V/chinese_external/prepare.py"
python "$V/chinese_external/audit_images.py"
python "$V/chinese_external/prepare.py" --fingerprints "$V/chinese_external/image_fingerprints.csv"
python "$S/build_manifests.py"
```

三域清单内的图片路径由本次运行生成。换机器或移动下载目录后，重新生成清单。Nutrition5k 训练清单含 2,595 餐，中餐训练清单含 1,663 张图，两库联合训练共 4,258 张。

## 复现六种方法

以下命令接续使用上面的 `B`、`V`、`S`。先对第一食堂运行作者基线，再训练仅用 Nutrition5k 的 LoRA。第一食堂作者基线的历史评测使用 GPU、批大小 32；仅在 CPU 上做推理检查时可改用 `--device cpu`。两个 9B 推理入口分别使用基础权重和这一适配器。

```bash
python "$B/scripts/eval_released.py" --device cuda:0 --batch-size 32 --manifest "$B/manifests/author_test_candidate.csv" --out "$B/reference/author_split_predictions.csv"
torchrun --standalone --nproc-per-node=2 "$V/direct_qwen35/train_direct.py"

zero="$V/external_holdout/direct9b_zero/predict.py"
lora="$V/direct_qwen35/predict.py"
python "$zero" --replicas 1 --output "$V/direct_qwen35/results/direct_zeroshot_raw.jsonl"
python "$lora" --replicas 1 --output "$V/direct_qwen35/results/direct_lora_raw.jsonl"
```

第二食堂和中餐复用同一组权重。为复算历史对比，这里保留原实验先评较大清单、再按图号选取目标区域的流程。联合训练入口也会补测余下中餐原图。

```bash
for cohort in external_holdout chinese_external; do
  d="$V/$cohort"
  images="$B/data/nutrition5k_dataset/imagery/realsense_overhead"
  if [ "$cohort" = chinese_external ]; then images="$d/images"; fi
  python "$B/scripts/eval_released.py" --manifest "$d/manifest.csv" --image-root "$images" --out "$d/resnet50_predictions.csv"
  python "$zero" --manifest "$d/manifest.csv" --image-root "$images" --replicas 1 --output "$d/direct9b_zero/raw.jsonl"
  python "$lora" --manifest "$d/manifest.csv" --image-root "$images" --replicas 1 --output "$d/direct9b/direct_lora_raw.jsonl"
done

python "$S/resnet_dfood/run.py"
bash "$S/joint_direct/run.sh"
```

联合 LoRA 脚本使用四张 GPU，与原实验的有效批量一致。可通过 `CUDA_VISIBLE_DEVICES` 选择卡号。分割路线冻结完整的 Qwen3.5-9B，训练区域、类别和克数预测头，再通过中餐营养密度表汇总五项数值。下列特征提取命令采用单卡。

```bash
(
  cd "$S/seg_weight"
  python fetch_seg.py
  python data.py
  python features.py --workers 1 --rank 0
  python fit.py
  python score.py
)

python "$S/compare.py"
python "$S/integrity/verify_scores.py"
```

`compare.py` 从原始模型输出生成 `comparison/predictions.csv` 和 `comparison/metrics.csv`。`verify_scores.py` 独立解析联合 LoRA 原始回答，核对分割输出、各图真值、有效样本数和全部五项 MAE。比较时会检查 1,533 个不同图号的覆盖情况。

## 其他 Qwen 路线

| 目标 | 运行顺序 |
|---|---|
| 3B 整盘估计 | `NutriScan_VLM/scripts/train_lora.py` 训练，`predict.py` 用基础权重或指定适配器推理，`evaluate.py` 评分。 |
| 食材名、克数、查表 | `ingredient_pipeline/prepare_training.py` 生成训练答案。3B 用 `scripts/train_lora.py --instruction-data NutriScan_VLM/ingredient_pipeline/training_data.json`；9B 用 `ingredient_qwen35/train_ingredients.py`。3B 依次运行 `ingredient_pipeline/predict_ingredients.py`、`lookup.py`、`evaluate_ingredients.py`，9B 使用 `ingredient_qwen35/predict.py` 和 `compare.py`。 |
| 逐食材直接估热量 | `item_kcal_qwen35/` 下依次运行 `prepare_training.py`、`train.py`、`predict.py` 和 `score.py`。分别保留零样本及 LoRA 输出，按食材求和，评价单位为 kcal。 |

3B 与逐食材实验的命令行参数可通过各自脚本的 `--help` 查看。公开方法有各自的模型依赖与推理条件。[公开方法运行入口](NutriScan_VLM/published_inference/README.md)
