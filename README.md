# 基于多模态大模型的虚假新闻核查助手

面向课程 **方向02：图形图像及多模态综合作业** 的初始仓库。  
系统定位为**多模态视觉-语言助手**（可解释核查）。

## 功能概览

- **数据**：`sample_data` / 可选 VLDBench → 指令微调 JSONL（含结构化推理链）
- **模型**：Qwen2.5-VL-7B-Instruct + QLoRA（可改 LoRA 秩 / 投影层）
- **能力**：高清图、多图输入、视频帧采样、复杂核查推理
- **Demo**：Gradio 交互界面，支持上传图像/视频并实时回答
- **评估**：检测 F1 + LLM-as-Judge（默认规则 Judge，可切换 GPT-4o）

## 目录结构

```text
app/gradio_demo.py          # Gradio Demo
configs/                    # 训练 / Demo / 评估配置
data/instruct/              # 本地样本转指令数据
data/vldbench/              # 可选：VLDBench 处理后的数据
sample_data/                # 原始中文图文样本
scripts/
  prepare_instruct_data.py  # sample_data → 指令 JSONL
  prepare_vldbench.py       # VLDBench → 指令 JSONL
  run_eval.py               # 评估
  start_demo.bat / .sh      # 一键启动
src/                        # 数据 / 模型 / 训练 / 推理 / 评估
reports/                    # 实验报告模板
```

## 环境安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

> Windows 上 `bitsandbytes` 可能不可用；可先用 `--mode mock` 跑通 Demo，或在 Linux/GPU 服务器做 QLoRA 微调。

## 一键启动 Demo

```bash
# Windows
scripts\start_demo.bat

# Linux / macOS
bash scripts/start_demo.sh
```

浏览器打开：`http://127.0.0.1:8787`

默认 **mock** 模式无需下载 7B 权重，即可演示结构化核查输出。  
切换真实 VLM：

```bash
python app/gradio_demo.py --mode vlm --model Qwen/Qwen2.5-VL-7B-Instruct
# 若已微调：
python app/gradio_demo.py --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter
```

## 数据准备

```bash
# 本地中文图文样本 → 指令数据
python scripts/prepare_instruct_data.py

# （可选）Hugging Face VLDBench → 指令数据
python scripts/prepare_vldbench.py --num-samples 500
```

输出：`data/instruct/{train,val,test}.jsonl`；VLDBench 写入 `data/vldbench/`。

## 指令微调（QLoRA）

```bash
# 先检查数据与配置
python -m src.train.train_qlora --config configs/train_qlora.yaml --dry-run

# 正式训练（需 GPU + 模型权重）
python -m src.train.train_qlora --config configs/train_qlora.yaml
```

消融建议：修改 `configs/train_qlora.yaml` 中 `lora.r`（8/16/32）与 `model.train_projector`。

## 评估

```bash
python scripts/run_eval.py --config configs/eval.yaml --limit 20
```

指标写入 `outputs/eval/metrics.json`。  
若使用 GPT-4o Judge：

```bash
set OPENAI_API_KEY=your_key
# 并将 configs/eval.yaml 中 judge.backend 改为 openai
```

## 与课程要求对照

| 要求 | 本仓库现状 |
|------|------------|
| 多模态数据清洗与对齐 | ✅ `scripts/prepare_instruct_data.py` |
| 开源 VLM + 微调 | ✅ Qwen2.5-VL + QLoRA 训练骨架 |
| 高清/多图/视频/复杂推理 | ✅ Demo 与 `sample_video_frames`；推理链输出 |
| 迭代优化（投影层/LoRA 秩） | ✅ 配置项已预留，待补齐实验结果 |
| 交互 Demo 一键启动 | ✅ Gradio + `start_demo.*` |
| GPT-4o / VLM 评测器 | ✅ `src/eval/llm_judge.py` |
| 完整实验报告 | ⏳ 模板见 `reports/` |

## 提交检查清单

- [ ] 推送到公开 GitHub 仓库
- [ ] 报告命名：`学号-姓名-02-Multimodal.md/.pdf`
- [ ] PR 至 `02-Multimodal/submissions/`
- [ ] PR 标题：`[作业02-Multimodal] 学号 姓名 - 多模态视觉语言助手`
- [ ] PR 描述附：代码仓库链接、Demo 链接、关键结果截图

## 路线图（从初始仓到满分仓）

1. 用更强模型重写 instruct 推理链（替代模板答案）
2. 完成 QLoRA 实训与 r=8/16/32 消融
3. 补充 NewsCLIPpings / 公开基准结果
4. 完善报告架构图、案例可视化与 Demo 截图
