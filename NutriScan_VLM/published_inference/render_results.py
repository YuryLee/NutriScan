"""Generate the Chinese comparison tables from the scored per-dish outputs."""
import csv
from pathlib import Path
from compare import OUT

LABEL = {
    "released_resnet50": "ResNet-50 · 课程参考项目发布权重",
    "direct_3b_lora": "Qwen2.5-VL-3B · LoRA 整餐",
    "ingredient_3b_lora": "Qwen2.5-VL-3B · LoRA 估克数查表",
    "ingredient_9b_lora": "Qwen3.5-9B · LoRA 估克数查表",
    "direct_9b_lora": "Qwen3.5-9B · LoRA 整餐",
    "item_9b_lora": "Qwen3.5-9B · LoRA 逐食材估热量",
    "gram_9b_zero_shot": "Qwen3.5-9B · 零样本估克数查表",
    "item_9b_zero_shot": "Qwen3.5-9B · 零样本逐食材估热量",
    "direct_3b_zero": "Qwen2.5-VL-3B · 零样本整餐",
    "ingredient_3b_zero": "Qwen2.5-VL-3B · 零样本估克数查表",
    "foodlmm_chat": "FoodLMM-Chat · 作者权重自由回答",
    "foodlmm_template": "FoodLMM-Chat · 固定模板读取回归头",
    "dietai_qwen": "DietAI24 · Qwen3.5-9B + 本地 USDA 检索",
    "llava7b_plain": "Tanabe 对照 · LLaVA-1.5-7B 无体积",
    "llava13b_plain": "Tanabe 对照 · LLaVA-1.5-13B 无体积",
    "llava13b_volume": "Tanabe 流程重建 · LLaVA-1.5-13B + 估计体积",
    "72b_one": "Khlaisamniang · Qwen2.5-VL-72B 单步",
    "72b_two": "Khlaisamniang · Qwen2.5-VL-72B 两步",
    "nomic_knn": "Nomic 五邻居 · 仅相似度加权平均",
    "nomic_knn_strict": "Nomic 五邻居 · 仅官方训练参考库",
    "mistral_ollama_rag_meal_strict": "Mistral Small 3.2 Ollama · 整餐检索，限官方训练参考库",
    "qwen35_rag_item_strict": "Qwen3.5-9B · 逐项检索，限官方训练参考库",
    "qwen35_rag_meal_strict": "Qwen3.5-9B · 整餐检索，限官方训练参考库",
}
for bb, name in (("qwen35","Qwen3.5-9B"),("mistral_bf16","Mistral Small 3.2 BF16"),
                 ("mistral_ollama","Mistral Small 3.2 Ollama")):
    for mode, label in (("vanilla_meal","单图整餐"),("rag_meal","检索后整餐"),
                        ("vanilla_item","单图逐项"),("rag_item","检索后逐项")):
        LABEL[bb+"_"+mode] = name+" · "+label


def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(rows):
    out = ["| 方法 | 有效热量数 | 热量 MAE (kcal) | 重量 MAE (g) | 蛋白质 MAE (g) | 碳水 MAE (g) | 脂肪 MAE (g) | 热量偏差 (kcal) | 热量绝对误差中位数 (kcal) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        vals = []
        for k in ("calories_kcal","mass_g","protein_g","carb_g","fat_g"):
            n = int(r[k+"_n"])
            val = f"{float(r[k+'_mae']):.2f}" if n else "—"
            if k != "calories_kcal" and n and str(n) != r["calories_kcal_n"]:
                val += f" ({n})"
            vals.append(val)
        bias = f"{float(r['kcal_signed_bias']):+.2f}" if r["kcal_signed_bias"] else "—"
        out.append("| "+" | ".join([LABEL[r["model"]],r["calories_kcal_n"]+"/"+r["group_n"],*vals,bias, (f"{float(r['kcal_median_abs_error']):.2f}" if r["kcal_median_abs_error"] else "—")])+" |")
    return out


def main():
    rows = read("metrics.csv")
    notes = [
        "# Nutrition5k 同餐推理指标",
        "MAE 为逐餐绝对误差的平均值，越小越好。偏差为预测减真值的平均值，负数代表低估。克数列括号给出了与热量列不同的有效餐数。破折号表示缺少该字段的预测。每项按可评餐数计算。",
        "## 基线作者随机划分的 649 份测试餐",
        "同一套 649 张俯拍 RGB 图片。其中 559 个餐号也在 FoodLMM 作者训练清单内，含 FoodLMM 的泛化比较请看下面的 90 餐。",
        "\n".join(table([r for r in rows if r["group"]=="all649"])),
        "## 基线作者与 FoodLMM 共同留出的 90 餐",
        "这 90 个餐号同时属于基线作者的测试划分与 FoodLMM / Nutrition5k 官方测试清单。它们规避了 FoodLMM 的直接餐号重合。课程参考模型、LoRA 和常规检索仍沿用基线作者的训练集，可能见到同盘不同扫描阶段。",
        "\n".join(table([r for r in rows if r["group"]=="foodlmm_test90"])),
        "## 限定检索参考库",
        "查询沿用相同 90 餐，仅保留同时处于官方与基线作者的训练集的 2,182 份参考餐。",
        "\n".join(table([r for r in rows if r["group"]=="official_reference_pool_90"])),
        "## 配对热量比较",
        "每一行只比较两个方法均能给出热量的餐。差值为第二种方法减第一种方法的 MAE。",
        "| 集合 | 第一种方法 | 第二种方法 | 共同有效餐数 | 第一种 MAE | 第二种 MAE | 差值 (kcal) |",
        ]
    contrasts = read("paired_contrasts.csv")
    ct = [notes.pop(),"|---|---|---|---:|---:|---:|---:|"]
    for r in contrasts:
        if r["metric"] == "calories_kcal":
            ct.append(f"| {r['group']} | {LABEL[r['first']]} | {LABEL[r['second']]} | {r['paired_n']} | {float(r['first_mae']):.2f} | {float(r['second_mae']):.2f} | {float(r['second_minus_first_mae']):+.2f} |")
    notes.append("\n".join(ct))
    notes.append("跨全部方法的共同有效子集及其各项 MAE 同样保存在 metrics.csv 的 paired_all 和 paired_foodlmm_test90 行，每个餐号可在 subsets.json 复核。[指标表](metrics.csv) · [逐餐真值与预测](per_meal.csv) · [配对差值](paired_contrasts.csv) · [子集餐号](subsets.json)")
    (OUT/"指标对比.md").write_text("\n\n".join(notes)+"\n")


if __name__ == "__main__":
    main()
