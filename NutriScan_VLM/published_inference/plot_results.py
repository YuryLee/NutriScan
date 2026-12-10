"""Plot meal energy MAE on the intersection of the two test splits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import math
from render_results import read, OUT

models = {
    "released_resnet50": "ResNet-50  课程作者权重",
    "direct_9b_lora": "Qwen3.5-9B  LoRA 整餐",
    "ingredient_9b_lora": "Qwen3.5-9B  LoRA 估重查表",
    "item_9b_lora": "Qwen3.5-9B  LoRA 逐食材热量",
    "foodlmm_chat": "FoodLMM-Chat  自由回答",
    "foodlmm_template": "FoodLMM-Chat  固定模板",
    "72b_one": "Qwen2.5-VL-72B  单步",
    "72b_two": "Qwen2.5-VL-72B  两步",
    "mistral_ollama_vanilla_meal": "Mistral 24B Q4  单图整餐",
    "mistral_ollama_rag_meal": "Mistral 24B Q4  检索整餐",
    "mistral_bf16_vanilla_meal": "Mistral 24B BF16  单图整餐",
    "mistral_bf16_rag_meal": "Mistral 24B BF16  检索整餐",
    "mistral_bf16_rag_item": "Mistral 24B BF16  检索逐项",
    "qwen35_vanilla_meal": "Qwen3.5-9B  单图整餐",
    "qwen35_rag_meal": "Qwen3.5-9B  检索整餐",
    "qwen35_rag_item": "Qwen3.5-9B  检索逐项",
    "dietai_qwen": "DietAI24  Qwen 本地版",
    "llava7b_plain": "LLaVA 7B  无体积",
    "llava13b_plain": "LLaVA 13B  无体积",
    "llava13b_volume": "LLaVA 13B  估计体积",
}

def main():
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    plt.rcParams.update({"font.family":["DejaVu Sans","Droid Sans Fallback"], "axes.unicode_minus":False})
    rows = {r["model"]:r for r in read("metrics.csv")
            if r["group"]=="foodlmm_test90" and r["calories_kcal_n"]!="0"}
    selected = [k for k in models if k in rows]
    fig, ax = plt.subplots(figsize=(10, 1.3+.43*len(selected)))
    tail = max(float(rows[k]["calories_kcal_mae"]) for k in selected)
    logarithmic = tail > 450
    for i,k in enumerate(selected):
        v = float(rows[k]["calories_kcal_mae"])
        n = int(rows[k]["calories_kcal_n"])
        color = "#406d8a" if k in list(models)[:4] else "#207e64"
        if logarithmic:
            ax.scatter(v, i, s=44, color=color, zorder=3)
        else:
            ax.barh(i,v,height=.52,color=color)
        ax.annotate(f"{v:.1f}" + (f"  ({n}/90)" if n<90 else ""), (v,i),
                    xytext=(7,0),textcoords="offset points",va="center",fontsize=9)
    ax.set_yticks(range(len(selected)),[models[k] for k in selected],fontsize=10)
    ax.invert_yaxis()
    if logarithmic:
        floor=min(float(rows[k]["calories_kcal_mae"]) for k in selected)*.8
        ax.set_xscale("log")
        ax.set_xlim(floor,tail*2)
        ticks=[n*10**m for m in range(math.floor(math.log10(floor)),math.ceil(math.log10(tail))+1)
               for n in (1,2,5) if floor<=n*10**m<=tail*1.6]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    else:
        ax.set_xlim(0,tail*1.3)
    ax.set_xlabel("整餐热量平均绝对误差 (kcal)" + ("，对数刻度" if logarithmic else ""))
    ax.grid(axis="x",alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.set_title("基线作者与 FoodLMM 共同留出的 90 份餐",loc="left",fontsize=14,pad=12)
    fig.tight_layout()
    fig.savefig(OUT/"energy_mae_90.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
