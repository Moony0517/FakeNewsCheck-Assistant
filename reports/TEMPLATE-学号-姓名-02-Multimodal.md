# 学号-姓名-02-Multimodal

> 提交前请将本文件重命名为：`学号-姓名-02-Multimodal.md` 或导出 PDF。

## 1. 题目与目标

**题目**：基于多模态大模型的虚假新闻核查助手

**目标**：构建支持图像/视频输入的视觉-语言助手，对新闻图文进行结构化核查推理，而不是仅输出真/假标签。

## 2. 相关工作

- TRUST-VL / TRUST-Instruct（可解释多模态虚假信息核查）
- LLaVA / Qwen2.5-VL 指令微调范式
- NewsCLIPpings 等图文一致性基准（可选英文对照实验）

## 3. 多模态架构

（在此插入架构图：`assets/figures/architecture.png`）

组件：

1. 视觉编码器 + 语言模型（Qwen2.5-VL-7B-Instruct）
2. 跨模态投影 / merger
3. QLoRA 适配器（注意力与 MLP 投影）
4. 结构化核查提示词（图像观察 → 图文一致性 → 可疑信号 → 结论）
5. Gradio 交互层（多图 / 视频抽帧）

## 4. 数据准备

- 原始数据：`sample_data` 中文图文对（0/1）
- 清洗与对齐：统一扫描图片扩展名，修复脏文件名；转换为指令 JSONL
- 指令化：`(图像, 新闻文本, 问题) → 推理链 + 判断`
- 后续增强：用更强 VLM 重写推理链，扩大至公开指令数据（LLaVA-Instruct / ChartQA 子集等）

## 5. 训练与迭代优化

- 基座：Qwen2.5-VL-7B-Instruct
- 方法：QLoRA
- 消融计划：
  - LoRA rank：`r=8 / 16 / 32`
  - 是否更新投影层 `train_projector`
  - 模板推理链 vs 强模型重写推理链

## 6. 实验结果

### 6.1 检测指标

| 设置 | Acc | P | R | F1 |
|------|-----|---|---|----|
| mock baseline |  |  |  |  |
| Qwen2.5-VL zero-shot |  |  |  |  |
| QLoRA r=16 |  |  |  |  |

### 6.2 推理质量（LLM-as-Judge）

| 设置 | evidence | coherence | inconsistency | alignment | overall |
|------|----------|-----------|---------------|-----------|---------|
| mock |  |  |  |  |  |
| QLoRA |  |  |  |  |  |

### 6.3 视觉结果展示

（插入 Demo 截图与典型成功/失败案例）

## 7. Demo 与复现

- 代码仓库：<GitHub 链接>
- Demo 链接：<本地/公网>
- 一键启动：`scripts/start_demo.bat`

## 8. 结论与不足

- 已完成：助手式交互、指令数据管线、QLoRA 训练骨架、Gradio Demo、Judge 评估骨架
- 待完善：真实大模型微调结果、更大规模数据、公开基准对比、视频复杂推理
