# 中餐相对深度图

DFood-TJ 的营养估计包提供照片、食物重量和营养标签。这里用固定权重的 Depth Anything V2 Large 从一张彩色照片估计相对深度。每幅图独立编码，亮处表示估计更靠近相机；深度图不带厘米尺度。它给 Qwen 提供了另一种解读照片几何结构的方式，推理使用的独立观测仍然只有原照片。[模型卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) · [DFood-TJ 数据发布](https://doi.org/10.57760/sciencedb.28012)

## 输入与映射

1. 按 EXIF 方向旋转原图，保持宽高比例缩放并黑色补边到 336×336。深度估计器与 Qwen 的第一张 RGB 图接收完全相同的照片像素。模型的预处理器再将这个视图调整到自身输入分辨率。
2. 取模型输出的相对逆深度，在 336×336 的坐标系中裁掉补边。用每张图自身有效内容的第 2 和第 98 百分位线性映射到 1–255，范围外截断。随后恢复到已定向照片的原分辨率。恒定黑图对照的所有像素都是 0。
3. Qwen 接收两幅图的独立视觉 token，并读到说明第二张图是从第一张估计的相对深度的提示。推理时模型看不到图号、分组或营养标签。ResNet-50 的对照把这幅相对图作为第四输入通道。

## 生成

先按仓库运行说明准备 DFood-TJ 图片和参与者隔离清单。传入清单只为读取图号和照片路径。执行生成时从测试区开始，训练阶段只使用训练清单中的样本。固定的官方修订号为 `7581137eff8d4e94f6e796d3baea0e9fa79b22d2`，模型权重 SHA-256 为 `4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9`。[固定版本](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/tree/7581137eff8d4e94f6e796d3baea0e9fa79b22d2)

```bash
V=NutriScan_VLM
M="$V/three_domain_study/manifests"
MODEL="$V/models/depth-anything-v2-large-hf"
hf download depth-anything/Depth-Anything-V2-Large-hf --revision 7581137eff8d4e94f6e796d3baea0e9fa79b22d2 --local-dir "$MODEL"
python "$V/rgbd_chinese/make_depth.py" --model "$MODEL" --manifests "$M/test_dfood_raw.csv" "$M/train_dfood.csv" --out local-runs/chinese-depth/maps
```

`depth_config.json` 记录模型、预处理配置、代码和清单指纹。估计器不在 DFood-TJ 上继续训练；继续训练营养估算模型的实验仅更新另一个模型的参数。[Qwen 中餐推理](README.md) · [Qwen 中餐继续训练](../rgbd_chinese_lora/README.md)
