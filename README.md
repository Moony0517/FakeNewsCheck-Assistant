# 基于多模态大模型的虚假新闻核查助手

面向课程 **方向02：图形图像及多模态综合作业** 的初始仓库。  
系统定位为**多模态视觉-语言助手**（可解释核查）。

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
```

## 环境安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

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

