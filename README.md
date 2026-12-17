# 面向虚假新闻核查的多模态视觉-语言助手

课程 **方向 02：图形图像及多模态综合作业**。基于开源 VLM **Qwen2.5-VL** + **QLoRA 指令微调**，
把传统“图文二分类器”改造成能**对话、解释、推理**的核查助手：输入新闻文本 + 图片（多图 / 视频抽帧），
输出结构化推理链（图像观察 → 图文一致性 → 可疑信号 → 结论 → 置信度），并支持追问、多图对比与通用图表问答。

> ⚠️ **当前是初始版本**。管线已在 CPU 上用“微型随机初始化的 Qwen2.5-VL”端到端验证通过，
> 但**尚未在真实 7B 权重上完成训练，也没有任何可引用的实验指标**。详见下方 [项目状态](#项目状态)。

## 一键启动 Demo

默认 **mock 模式**：不需要 GPU、不下载权重，几十秒内可看到完整交互流程。

```bash
# Windows
scripts\start_demo.bat
# Linux / macOS
bash scripts/start_demo.sh
```

首次运行会自动创建 `.venv`、安装轻量依赖 `requirements.txt`、生成指令数据，然后打开 <http://127.0.0.1:8787>。

Demo 三个标签页：

| 标签页 | 功能 |
|---|---|
| 图文核查 | 新闻文本 + 多图 / 视频（自动均匀抽帧）→ **流式**输出结构化推理链，可**追问** |
| 多图对比 | 上传 ≥2 张“声称同一事件”的图片，判断是否一致 |
| 图表/图像问答 | 通用视觉问答（图表、文档截图、视频帧），使用无核查人设的提示词 |

> mock 模式只是占位：核查走关键词启发式，多图对比走感知哈希（dHash/aHash），**不是模型推理**，
> 界面和输出里都会明确标注。其结果**不得**用于报告指标。

### 切换真实 VLM（需要 NVIDIA GPU）

```bash
pip install -r requirements-vlm.txt          # Windows 请先按 pytorch.org 安装 CUDA 版 torch
# 国内网络：set HF_ENDPOINT=https://hf-mirror.com
python app/gradio_demo.py --mode vlm                                   # 基座模型
python app/gradio_demo.py --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter   # 微调后
# 显存不足可换小模型：--model Qwen/Qwen2.5-VL-3B-Instruct ； 高清图占显存可调 --max-pixels
```

## 完整实验流程

```bash
# 0) 环境
pip install -r requirements-vlm.txt
pytest -q                                      # 单元测试（CPU，10 秒）
python scripts/smoke_tiny_vlm.py [--projector] # 端到端 CPU 冒烟：微型 Qwen2.5-VL 推理+LoRA 训练+重载

# 1) 数据：清洗 / 去重 / 防泄漏 → data/instruct/{train,val,test}.jsonl + stats.json
python scripts/prepare_instruct_data.py

# 2) 用强 VLM 蒸馏“真正看过图”的推理链（替换模板答案；见下文“数据”）
export OPENAI_API_KEY=sk-...                   # PowerShell: $env:OPENAI_API_KEY="sk-..."
# 可选: export OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1  (用 qwen2.5-vl-72b-instruct)
python scripts/generate_reasoning.py --model gpt-4o
python scripts/prepare_instruct_data.py --answers data/teacher/answers.jsonl --teacher-only

# 3) (可选) 混入 ChartQA 通用数据，缓解遗忘；再在 configs/train_qlora.yaml 里把 train_jsonl 改成列表
python scripts/prepare_chartqa.py --num-samples 300

# 4) QLoRA 微调（--dry-run 可在无 GPU 时检查数据与编码）
python -m src.train.train_qlora --config configs/train_qlora.yaml --dry-run
python -m src.train.train_qlora --config configs/train_qlora.yaml

# 5) 评估：零样本基座 vs 微调；Judge 看得到图片
python scripts/run_eval.py --mode vlm --tag zeroshot --judge openai
python scripts/run_eval.py --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter --tag r16 --judge openai
python scripts/eval_chartqa.py --tag base --num-samples 200
python scripts/eval_chartqa.py --tag r16 --lora outputs/qwen25vl-qlora-r16/lora_adapter --num-samples 200

# 6) 消融：LoRA 秩 {8,16,32} × 是否更新投影层，自动训练+评估+汇总到 outputs/eval/summary.md
python scripts/run_ablation.py --dry-run
```

### 没有本地 GPU？用 Kaggle 免费 T4 做冒烟

导入 `notebooks/kaggle_smoke.ipynb`（Settings 选 GPU T4、开启 Internet），按 cell 顺序运行即可：
克隆仓库 → 单测 → dry-run → 3B 的 QLoRA 冒烟训练 → 重载适配器推理 → 打包下载。
T4 不支持原生 bf16，代码会自动改用 fp16；若出现 OOM 或 loss=nan，调小 `--max-pixels`。

## 方法设计

| 要求 | 本项目做法 |
|---|---|
| 数据准备 | 原始图文二分类样本 → `(system, user, assistant)` 指令格式；清洗（空文本/坏图/AVIF 解码）、重复检测、**跨划分泄漏检测**；assistant 答案可由教师 VLM 蒸馏，`meta.answer_source` 记录来源 |
| 模型与微调 | Qwen2.5-VL-7B-Instruct + QLoRA(4bit NF4)。LoRA 只挂**语言模型**线性层（正则排除视觉塔，避免误伤同名的视觉 MLP）；视觉塔 4bit 时保持 bf16 |
| 核心功能 | 高清图（`max_pixels` 控制动态分辨率）、多图、视频均匀抽帧、结构化推理、多轮追问、多图对比 |
| 迭代优化 | `--lora-r` / `--train-projector`（投影层 `merger` 通过 `modules_to_save` 训练并随适配器保存）/ 训练数据混合（`train_jsonl` 可为列表） |
| 部署 | Gradio Blocks：流式输出（`TextIteratorStreamer`）、追问、一键启动脚本 |
| 评估 | 检测 F1/Acc + LLM-as-Judge（GPT-4o / 兼容接口，Judge 可见图片与权威标签）+ ChartQA relaxed accuracy |

训练细节：真实多模态 SFT——图像经 processor 注入，**仅对 assistant 回答计算 loss**（prompt 段 label=-100）；
超长样本优先截断新闻正文而不是截断序列（截断会破坏图像 token）。

### 评估口径（避免“F1=1.0”式自欺）

- 正类 = 虚假。**“存疑”与无法解析的输出一律按答错计入**，并单独报告 `coverage`（给出明确结论的比例），不会被悄悄丢弃。
- `run_eval.py` 对 mock 模式、rule judge 都会在 `metrics.json` 里写 WARNING；rule judge 只检查格式，**不代表推理质量**。
- 报告里的推理质量请用 `--judge openai`，并人工抽查 ≥30 条计算与 Judge 的一致性（参考 Fact-R1 的做法）。

## 数据

- `sample_data/`：原始中文图文样本（0=真实，1=虚假），train 100 / val 31 / test 60。
- **发现的问题**：原 val 集 31 条中有 30 条与 test 文本完全重复（标签一致），即旧的 val 指标本质上是在 test 上算的；
  另有 3 条 test 文本为空、17 张 `.avif` 图片默认无法解码。清洗脚本已处理：丢弃泄漏/空文本，装 `pillow-avif-plugin` 解码 AVIF，
  并从 train 按标签分层抽 15% 作为新 val。当前结果：**train 84 / val 17 / test 57**（见 `data/instruct/stats.json`）。
- **答案来源**：仓库内置的 `data/instruct/*.jsonl` 使用 `bootstrap_template` 模板答案，**只是为了让流程能跑通**——
  模板没有看图，只会让模型学到格式与标签先验，不应用于正式训练。正式训练请先执行蒸馏步骤。
- 数据规模很小（几十条）。正式实验建议扩充到数千条（CHEF / 中文辟谣数据 / NewsCLIPpings 子集），见路线图。

## 目录结构

```text
app/gradio_demo.py            # Gradio Demo（核查 / 多图对比 / 图表问答）
configs/                      # train_qlora.yaml / eval.yaml / demo.yaml
src/
  data/                       # 样本扫描、清洗、转指令格式
  inference/assistant.py      # 助手核心：mock / vlm、流式、多轮、多图
  models/load_vlm.py          # Qwen2.5-VL 加载（4bit、LoRA、processor 像素预算）
  train/{data,train_qlora}.py # 多模态 SFT 数据管线 + QLoRA 训练
  eval/{metrics,llm_judge}.py # F1 / relaxed acc / LLM-as-Judge
  utils/{prompts,video,images}.py
scripts/                      # 数据准备、蒸馏、评估、消融、ChartQA、冒烟测试、一键启动
tests/test_core.py            # 单元测试
assets/figures/architecture.md
```

## 项目状态

| 模块 | 状态 |
|---|---|
| Gradio Demo（mock） | ✅ 已验证（含流式、多图、对比） |
| 数据清洗 / 指令格式 / 防泄漏 | ✅ |
| 多模态 SFT 管线（图像注入、loss 掩码、LoRA、投影层） | ✅ 微型模型端到端验证（transformers 5.27 + peft 0.22） |
| vlm 推理 / 流式 / 多轮 / LoRA 重载 | ✅ 微型模型验证 |
| 真实 7B 权重上的 4bit QLoRA 训练 | ⏳ **未验证**（本机无 GPU；`bitsandbytes` 路径需在 GPU 机器上首跑） |
| 教师蒸馏推理链 | ⏳ 脚本与校验已就绪，**尚未生成数据** |
| 基线 / 微调 / 消融 / ChartQA 指标 | ⏳ 脚本就绪，**无结果** |
| LLM-as-Judge 与人工一致性 | ⏳ 待做 |

### 路线图

1. 在 GPU 机器（≥16GB 显存，7B；10GB 级可用 3B）上冒烟训练 `--max-samples 8`，确认 4bit 路径。
2. 扩充数据并蒸馏推理链，人工抽检教师通过率与幻觉率。
3. 零样本 vs 微调、LoRA 秩 / 投影层消融、ChartQA 遗忘检查，填入报告。
4. 可选：NewsCLIPpings 英文子集作为公开基准；粘贴新闻链接自动抓取；Question-aware 视觉特征（TRUST-VL 思路的简化版）。

## 参考

- TRUST-VL（EMNLP 2025）：可解释的多模态虚假信息检测，结构化推理链指令数据。
- Fact-R1：用多个 VLM 作为评测器并与人工评估对比。
- Qwen2.5-VL：<https://github.com/QwenLM/Qwen2.5-VL>

> 引用论文中的具体数字前，请自行核对原文。
