# 多模态架构图

## 模型结构与推理流程

```mermaid
flowchart TB
  U["用户输入：新闻文本 + 多图 / 视频"] --> D["Gradio Demo<br/>图文核查 · 多图对比 · 图表问答"]
  D --> V["图像预处理<br/>多图归一化 / 视频均匀抽帧<br/>max_pixels=301056"]
  D --> P["提示词组装<br/>核查 / 多图对比 / 通用问答"]

  subgraph M["Qwen2.5-VL-3B-Instruct"]
    VE["视觉编码器 ViT<br/>冻结"] --> PJ["投影层 merger<br/>默认冻结，消融时开启训练"]
    PJ --> LM["语言模型<br/>4bit NF4 量化，主干冻结"]
    LR["LoRA 适配器<br/>注意力层 + MLP 层<br/>最优 r=32, alpha=64"] -.-> LM
  end

  V --> VE
  P --> LM
  LM --> R["流式结构化推理链<br/>图像观察 → 图文一致性 → 可疑信号 → 结论 → 置信度"]
  R --> F["多轮追问"]
  F --> P
```

投影层消融时，`merger` 通过 `modules_to_save` 整体训练，基座改用 fp16 加载。

## 数据、训练与评估流程

```mermaid
flowchart TB
  A["自建中文图文样本 sample_data"] --> B["清洗与防泄漏<br/>空文本 / 坏图 / AVIF / 重复 / 跨划分泄漏"]
  B --> C["指令数据<br/>train / val / test"]
  C --> T["教师蒸馏 qwen3.8-flash<br/>标签条件生成五段式推理链"]
  T --> S["QLoRA 指令微调<br/>train 81 / val 16<br/>仅对回答部分计算 loss"]
  S --> AD["LoRA 适配器<br/>r=8 / 16 / 32，r=16 + 投影层"]
  AD --> E1["主测试集 57 条<br/>覆盖率 / 准确率 / F1 / LLM-as-Judge"]
  C --> E1
  AD --> E2["ChartQA 保留性评测<br/>test 子集 100 条"]
  AD --> E3["ReMMDBench 泛化预实验<br/>中文额外测试 20 条"]
  AD --> DM["Kaggle T4 真实 VLM Demo<br/>加载 r=32 适配器"]
```

ChartQA 只用于评测，没有混入正式训练。ReMMDBench 的两次重训使用其预留样本，额外测试的 20 条不参与训练。
