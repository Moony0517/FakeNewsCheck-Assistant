# 实验记录（持续更新）

## 数据
- 来源：`sample_data/`（图文新闻，label 0=真实，1=虚假）
- 教师蒸馏：`qwen3.8-flash`（百炼国际站 OpenAI 兼容接口），标签条件式生成，五段结构
  - 101 条 train+val 中：接受 97，被拒 2（教师判断与标签不一致），接口内容审核拦截 2
  - 最终：train 81 / val 16 / test 57（test 保留模板答案，仅用于标签评测）
- 人工抽查：24 条（虚假 12 / 真实 12）→ 相符 24，幻觉 0，其他问题 0（样本量小，只能说“抽检未发现”）
- 已知缺陷：教师置信度几乎全是 90–100，不校准；无“存疑”样本，微调后不会输出“存疑”

## 训练
- Qwen2.5-VL-3B-Instruct，QLoRA（4bit NF4），LoRA r=16，仅语言模型，3 epoch，max_pixels=301056，Kaggle T4 fp16
- train loss 1.87 → 1.08，eval_loss 1.264，耗时约 15 分钟
- 适配器：Kaggle `/kaggle/working/adapter_teacher/lora_adapter`（**未下载，会话结束即丢失，需要时重训**）

## 评测（test 57 条，Judge=qwen3.8-flash 且与教师同系列，存在偏向）

| 设置 | coverage | accuracy | precision | recall | F1 | macro-F1 | Judge 均分 |
|---|---|---|---|---|---|---|---|
| 基座零样本（原始提示词） | 1.75% | 0.0% | 0 | 0 | 0 | 0 | 3.625 (n=56) |
| 基座 + 格式提示（`--format-hint`） | 50.9% | 33.3% | 34.6% | 30.0% | 32.1% | 33.3% | 3.469 (n=56) |
| 微调 QLoRA r=16 | 98.2% | 84.2% | 86.2% | 83.3% | 84.7% | 84.2% | 3.808 (n=56) |

说明：
- 零样本 coverage 低不是被截断：57 条里 56 条写了“推理结论”小节，但只做模糊陈述（“真实性值得怀疑”），不给“真实/虚假”。
- 无法解析、“存疑”均按错误计入。
- Judge 因内容审核跳过 1 条。
- 测试集小，准确率置信区间约 ±10 个百分点。

## 待办
1. Kaggle 跑 `zeroshot_hint`（命令见 README / 聊天记录），补全上表。
2. 消融：LoRA rank 8/16/32 × 是否训练 projector（`scripts/run_ablation.py` 已支持透传与断点续跑）。r16 无 projector 复用 `ft_r16`。训练 projector 时自动禁用 4bit（fp16 加载 3B），因 QLoRA+modules_to_save(merger) 不兼容。
3. ChartQA 保留性评测（`scripts/prepare_chartqa.py` + `scripts/eval_chartqa.py`）。
4. 换独立 Judge 或做 Judge-人工一致性抽样。
5. 扩充数据（当前仅 97 条教师样本）。
6. 保存适配器（下载 zip 或存为 Kaggle Dataset）。
7. 写报告、录 demo、确认 README 一键启动。
