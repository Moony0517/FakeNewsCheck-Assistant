# 面向虚假新闻核查的多模态视觉-语言助手

课程 **方向 02：图形图像及多模态综合作业**。基于开源 VLM **Qwen2.5-VL** + **QLoRA 指令微调**，
把传统“图文二分类器”改造成能**对话、解释、推理**的核查助手：输入新闻文本 + 图片（多图 / 视频抽帧），
输出结构化推理链（图像观察 → 图文一致性 → 可疑信号 → 结论 → 置信度），并支持追问、多图对比与通用图表问答。

> 学生模型为 **Qwen2.5-VL-3B-Instruct**（Kaggle T4 QLoRA）；教师蒸馏与 LLM-as-Judge 使用百炼 `qwen3.8-flash`。
> 测试集 57 条上，最优配置 **LoRA r=32、不训投影层**：准确率约 **89.5%**，F1 约 **90.6%**。详见 [项目状态](#项目状态) 与 `docs/experiment_log.md`。

## 一键启动 Demo

本机默认 **mock 模式**：只演示界面，不加载真实模型。给老师看时请用下面的 Kaggle 真实 VLM Demo。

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

### 给老师看的真实 VLM Demo（Kaggle T4）

本机没有 NVIDIA 显卡，真实推理放到 Kaggle：

1. 导入 `notebooks/kaggle_demo.ipynb`
2. Settings 选 GPU T4，打开 Internet
3. Add Input：原来的 `r32_adapter.zip`
4. 全部运行，打开最后一格给出的 `gradio.live` 链接

页面顶部应显示 **VLM 模式** 和 LoRA 路径。课堂展示前建议先录一段操作视频，防止现场 GPU 会话中断。
适配器权重较大，未放入仓库；复现时先按下文第 4 步训练 r=32 适配器。

### 本机真实 VLM（需要 NVIDIA GPU）

```bash
pip install -r requirements-vlm.txt          # Windows 请先按 pytorch.org 安装 CUDA 版 torch
# 国内网络：set HF_ENDPOINT=https://hf-mirror.com
python app/gradio_demo.py --mode vlm --model Qwen/Qwen2.5-VL-3B-Instruct --max-pixels 301056
python app/gradio_demo.py --mode vlm --model Qwen/Qwen2.5-VL-3B-Instruct --lora artifacts/r32/lora_adapter --max-pixels 301056
# 高清图占显存可再调小 --max-pixels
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
# PowerShell:
#   $env:OPENAI_API_KEY="你的key"
#   $env:OPENAI_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
python scripts/generate_reasoning.py --model qwen3.8-flash --no-thinking --max-tokens 1000
python scripts/prepare_instruct_data.py --answers data/teacher/answers.jsonl --teacher-only

# 3) (可选) 混入 ChartQA 通用数据，缓解遗忘；正式实验未使用，ChartQA 仅用于第 5 步的保留性评测
python scripts/prepare_chartqa.py --num-samples 300

# 4) QLoRA 微调（--dry-run 可在无 GPU 时检查数据与编码）；Kaggle T4 请加 --model 与 --max-pixels
python -m src.train.train_qlora --config configs/train_qlora.yaml --dry-run
python -m src.train.train_qlora --config configs/train_qlora.yaml --model Qwen/Qwen2.5-VL-3B-Instruct --lora-r 32 --max-pixels 301056 --num-epochs 3

# 5) 评估：零样本基座 vs 微调；Judge 看得到图片
python scripts/run_eval.py --mode vlm --model Qwen/Qwen2.5-VL-3B-Instruct --format-hint --tag zeroshot_hint --judge openai --judge-model qwen3.8-flash --max-pixels 301056
python scripts/run_eval.py --mode vlm --model Qwen/Qwen2.5-VL-3B-Instruct --lora outputs/qwen25vl-qlora-r32/lora_adapter --tag r32 --judge openai --judge-model qwen3.8-flash --max-pixels 301056
python scripts/eval_chartqa.py --tag base3b --num-samples 100
python scripts/eval_chartqa.py --tag r32 --lora outputs/qwen25vl-qlora-r32/lora_adapter --num-samples 100

# 6) 消融：脚本默认跑 LoRA 秩 {8,16,32} × 是否更新投影层；实际完成 r=8/16/32 与 r=16+投影层
python scripts/run_ablation.py --dry-run
```

### 没有本地 GPU？用 Kaggle 免费 T4 做冒烟

导入 `notebooks/kaggle_smoke.ipynb`（Settings 选 GPU T4、开启 Internet），按 cell 顺序运行即可：
克隆仓库 → 单测 → dry-run → 3B 的 QLoRA 冒烟训练 → 重载适配器推理 → 打包下载。
T4 不支持原生 bf16，代码会自动改用 fp16；若出现 OOM 或 loss=nan，调小 `--max-pixels`。

## 方法设计

多模态架构图见 [assets/figures/architecture.md](assets/figures/architecture.md)。

| 要求 | 本项目做法 |
|---|---|
| 数据准备 | 原始图文二分类样本 → `(system, user, assistant)` 指令格式；清洗（空文本/坏图/AVIF 解码）、重复检测、**跨划分泄漏检测**；assistant 答案可由教师 VLM 蒸馏，`meta.answer_source` 记录来源 |
| 模型与微调 | Qwen2.5-VL-3B-Instruct + QLoRA(4bit NF4)。LoRA 只挂**语言模型**线性层（正则排除视觉塔，避免误伤同名的视觉 MLP）；训练投影层时改用 fp16 全量加载 |
| 核心功能 | 动态分辨率（`max_pixels` 可调，T4 实验取 301056）、多图、视频均匀抽帧、结构化推理、多轮追问、多图对比 |
| 迭代优化 | `--lora-r` / `--train-projector`（投影层 `merger` 通过 `modules_to_save` 训练并随适配器保存）/ 训练答案由模板替换为教师蒸馏；代码支持数据混合，正式实验未使用 |
| 部署 | Gradio Blocks：流式输出（`TextIteratorStreamer`）、追问、一键启动脚本；真实 VLM 在 Kaggle T4 运行 |
| 评估 | 检测 F1/Acc + LLM-as-Judge（`qwen3.8-flash`，Judge 可见图片与权威标签）+ ChartQA relaxed accuracy |

训练细节：真实多模态 SFT——图像经 processor 注入，**仅对 assistant 回答计算 loss**（prompt 段 label=-100）；
超长样本优先截断新闻正文而不是截断序列（截断会破坏图像 token）。

### 评估口径（避免“F1=1.0”式自欺）

- 正类 = 虚假。**“存疑”与无法解析的输出一律按答错计入**，并单独报告 `coverage`（给出明确结论的比例），不会被悄悄丢弃。
- `run_eval.py` 对 mock 模式、rule judge 都会在 `metrics.json` 里写 WARNING；rule judge 只检查格式，**不代表推理质量**。
- 报告里的推理质量请用 `--judge openai`，并人工抽查 ≥30 条计算与 Judge 的一致性（参考 Fact-R1 的做法）。

## 数据

- `sample_data/`：自建中文图文样本，借助生成式模型构造（0=真实，1=虚假），train 100 / val 31 / test 60。
- **发现的问题**：原 val 集 31 条中有 30 条与 test 文本完全重复（标签一致），即旧的 val 指标本质上是在 test 上算的；
  另有 3 条 test 文本为空、17 张 `.avif` 图片默认无法解码。清洗脚本已处理：丢弃泄漏/空文本，装 `pillow-avif-plugin` 解码 AVIF，
  并从 train 按标签分层抽 15% 作为新 val。教师蒸馏并丢弃无答案样本后：**train 81 / val 16 / test 57**（见 `data/instruct/stats.json`）。
- **答案来源**：`train` / `val` 已替换为教师蒸馏答案（`teacher:qwen3.8-flash`，train 81 / val 16）；`test` 57 条保留模板答案，仅用于标签评测。
- 数据规模很小（清洗后共 154 条），测试集 57 条的准确率波动约 ±10 个百分点。
- **辅助数据**：ChartQA test 子集 100 条用于保留性评测；ReMMDBench 中文样本用于泛化预实验。早期拉取的 VLDBench 英文样本未用于正式训练。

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
notebooks/                    # Kaggle 冒烟、r=32 重训与 ChartQA、真实 Demo、ReMMD 预实验
docs/experiment_log.md        # 实验记录
tests/test_core.py            # 单元测试
assets/figures/architecture.md
```

## 项目状态

| 模块 | 状态 |
|---|---|
| Gradio Demo（mock） | ✅ 已验证（含流式、多图、对比）；一键启动 `scripts/start_demo.bat` |
| 真实 VLM Demo | ✅ Kaggle T4 加载 r=32 适配器，已录制图文核查过程 |
| 数据清洗 / 指令格式 / 防泄漏 | ✅ |
| 教师蒸馏推理链 | ✅ `qwen3.8-flash`，train 81 / val 16；抽检 24 条未发现幻觉 |
| 3B 上的 4bit QLoRA 训练与重载 | ✅ Kaggle T4 已跑通（r=8/16/32；投影层需 fp16 加载） |
| 基线 / 微调 / 消融 | ✅ 见下表与 `docs/experiment_log.md` |
| ChartQA 保留性评测 | ✅ n=100：基座 65% → r=32 62%（轻微下降，未见灾难性遗忘） |
| ReMMDBench 泛化预实验 | ✅ 额外测试 20 条：原 r=32 为 55%，两次重训后均为 50% |
| LLM-as-Judge 与人工一致性 | ⏳ 可选加分项 |

### 主结果（test 57，正类=虚假）

| 设置 | coverage | accuracy | F1 | Judge |
|---|---|---|---|---|
| 基座 + 格式提示 | 50.9% | 33.3% | 32.1% | 3.47 |
| QLoRA r=8 | 98.2% | 87.7% | 88.1% | 3.63 |
| QLoRA r=16 | 98.2% | 84.2% | 84.7% | 3.81 |
| **QLoRA r=32** | **98.2%** | **89.5%** | **90.6%** | **4.09** |
| r=16 + 投影层 | 93.0% | 78.9% | 80.0% | 3.96 |

基座零样本（原始提示词）几乎不输出「真实/虚假」，严格准确率接近 0，不能单独当作能力指标。测试集很小，准确率波动约 ±10 个百分点。Judge 与教师同系列，存在偏向。投影层消融使用 fp16 加载，与 4bit 对照组存在精度差异。

### 路线图

1. 撰写课程报告（方法、实验表、ChartQA、局限）。
2. 补录多图对比与图表问答两个 Demo 页面。
3. 可选：独立 Judge / 人工一致性；扩充中文图文数据。

## 参考

- TRUST-VL（EMNLP 2025）：可解释的多模态虚假信息检测，结构化推理链指令数据。
- Fact-R1：用多个 VLM 作为评测器并与人工评估对比。
- Qwen2.5-VL：<https://github.com/QwenLM/Qwen2.5-VL>

> 引用论文中的具体数字前，请自行核对原文。
