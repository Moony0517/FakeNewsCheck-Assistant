# 数据说明

## 原始数据（二分类）

默认使用仓库内 `sample_data/`：

```
sample_data/{train,val,test}/{0,1}/sample*/{text.txt, image*}
```

- `0` = 真实新闻
- `1` = 虚假新闻

## 指令数据（助手微调）

运行：

```bash
python scripts/prepare_instruct_data.py
```

将生成：

```
data/instruct/train.jsonl
data/instruct/val.jsonl
data/instruct/test.jsonl
```

每条样本包含：

- `images`: 图片路径列表（可扩展多图）
- `messages`: system / user / assistant 对话
- `label` / `verdict`: 便于评估

当前 assistant 答案为 **bootstrap 模板推理链**。后续可用 GPT-4o / Qwen2.5-VL-72B 重写，对齐 TRUST-Instruct 风格的事实核查工作流。

## 可选：VLDBench

```bash
python scripts/prepare_vldbench.py --num-samples 500
```

会在 `data/vldbench/` 生成图片与 `train.jsonl`（若已有旧版 `train_data.json`，可保留作对照）。
