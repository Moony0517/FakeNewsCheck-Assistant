# 系统架构图（可导出为报告插图）

```mermaid
flowchart LR
  U[用户: 文本 + 图像/视频] --> D[Gradio Demo]
  D --> P[提示词组装<br/>结构化核查指令]
  D --> V[视频帧采样 / 多图归一化]
  V --> M[Qwen2.5-VL-7B]
  P --> M
  M --> L[可选 QLoRA Adapter]
  L --> R[结构化推理链输出<br/>观察→一致性→可疑点→结论]
  R --> E[评估<br/>F1 + LLM-as-Judge]
```

数据流：

```mermaid
flowchart TB
  A[sample_data 二分类图文] --> B[清洗对齐 discover_samples]
  B --> C[convert_instruct → JSONL]
  C --> T[QLoRA 指令微调]
  C --> Ev[离线评估]
  T --> Ad[lora_adapter]
  Ad --> Inf[FakeNewsVerificationAssistant]
```
