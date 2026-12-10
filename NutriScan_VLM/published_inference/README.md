# 公开方法的本地对照

这些实验使用同一份重建的第一食堂 649 餐测试清单。各方法能输出的指标和格式有所不同，结果 CSV 保留了每个目标的有效分母。FoodLMM 训练名单包含其中 559 餐，另有 90 餐与其公开测试名单重合；评价 FoodLMM 跨餐号泛化时可单看该交集。[比较表](comparison/metrics.csv) · [汇总代码](compare.py)

| 方法 | 本地实现与运行入口 |
|---|---|
| FoodLMM | 将作者源码克隆到 `foodlmm/upstream`，固定到 `b1c52d8ea94ef19e4801dbb5a13673732bafce27`。在独立环境安装作者依赖及 Transformers 4.31.0，进入 `foodlmm` 运行 `python fetch_weights.py`，再运行 `python infer.py --fixed-template` 和 `python score.py --fixed-template`。原始自由回答和固定五标记模板分别计分。使用 FoodLMM-Chat 发布权重。[作者代码](https://github.com/YuehaoYin/FoodLMM/tree/b1c52d8ea94ef19e4801dbb5a13673732bafce27) |
| 两步估算 | `twostep/fetch_model.py` 获取 Qwen2.5-VL-72B-Instruct-AWQ，`build_awq.py` 编译 AWQ 扩展。进入该目录运行 `infer.py` 和 `score.py`。重建的论文提示见 `prompts.py`，对照包含直接整盘估算和先列食材份量再估营养。[论文](https://openaccess.thecvf.com/content/CVPR2025W/MTF/html/Khlaisamniang_Decomposing_Food_Images_for_Better_Nutrition_Analysis_A_Nutritionist-Inspired_Two-Step_CVPRW_2025_paper.html) |
| NutriVisRAG | `nutrivisrag/retrieve.py --encoder <目录>` 用 Nomic Vision 的 ONNX 权重检索训练集，可用 `--official-only` 构建更严格的参考库。然后选 `qwen_control.py`、`mistral_hf.py` 或 Ollama 的 `infer.py`；`retrieval_only.py` 给出纯检索结果。Hugging Face Mistral 路线使用 mistral-common 1.9.1，检索需要 onnxruntime。历史 Ollama 审计使用带提示渲染调试的本地服务，本仓收录客户端及审计代码。[模型版本与后端](nutrivisrag/run_config.json) |
| CalorieLLaVA 相关对照 | 对照采用公开 LLaVA-1.5 基座及本地重建的体积提示路线。将 LLaVA 权重放在 `NutriScan_VLM/models/` 下对应目录，7B 运行 `caloriellava/run.py`，13B 用 `run13.py`。几何分支在 `geometry/`，涉及 Grounding DINO、SAM 和 Marigold，深度估计需要 diffusers。这些数值对应本地对照条件。[7B 权重版本](caloriellava/manifest.json) |
| DietAI24 | 本地移植以 Qwen3.5-9B 和 TF-IDF 替代原系统的商业模型与嵌入服务。将 USDA FNDDS 2019–2020 JSON 包存为 `dietai24/FNDDS_2019-2020.zip`，安装 scikit-learn，再在该目录运行 `run.py`、`resolve_portions.py`、`score.py evaluation_resolved`。[作者代码](https://github.com/Runz96/DietAI24/tree/8bc77c37bbf68230c03f813ca5a8777bae9c67fa) · [USDA 数据包](https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_json_2022-10-28.zip) |
