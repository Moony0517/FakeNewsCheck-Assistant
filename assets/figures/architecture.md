# 系统架构图（可导出为报告插图）

```mermaid
flowchart LR
  U["用户: 文本 + 多图 / 视频"] --> D[Gradio Demo]
  D --> V["视频均匀抽帧 / 多图归一化"]
  V --> M["Qwen2.5-VL-7B (4bit)"]
  D --> P["提示词组装: 核查 / 多图对比 / 通用问答"]
  P --> M
  L["QLoRA 适配器 (语言模型 LoRA + 可选投影层)"] -.-> M
  M --> R["流式结构化推理链: 观察 → 一致性 → 可疑信号 → 结论 → 置信度"]
  R --> F["追问 (多轮上下文)"]
  F --> M
```

训练与评估数据流：

```mermaid
flowchart TB
  A["sample_data 图文二分类"] --> B["清洗: 空文本 / 坏图 / AVIF / 重复 / 跨划分泄漏"]
  B --> C["指令 JSONL (bootstrap 模板答案)"]
  C --> T1["generate_reasoning.py: 教师 VLM 蒸馏 + 校验"]
  T1 --> C2["指令 JSONL (teacher 答案)"]
  G["ChartQA 子集 (通用数据混合)"] --> S
  C2 --> S["多模态 SFT: 图像注入 + 仅 assistant 计 loss"]
  S --> Ad["lora_adapter"]
  Ad --> E["评估: F1/Acc (存疑计错) + LLM-as-Judge + ChartQA"]
  Ad --> Inf["Demo 推理"]
```
