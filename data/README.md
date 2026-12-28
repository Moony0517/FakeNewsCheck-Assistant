# 数据说明

## 原始数据（二分类）

仓库内 `sample_data/{train,val,test}/{0,1}/sample*/{text.txt, image*}`，0=真实，1=虚假。样本为自建数据，借助生成式模型构造。

## 指令数据（助手微调）

```bash
python scripts/prepare_instruct_data.py                      # 清洗 + 转换
python scripts/prepare_instruct_data.py --answers data/teacher/answers.jsonl --teacher-only   # 使用教师推理链
```

输出 `data/instruct/{train,val,test}.jsonl` 与 `stats.json`（保留数、丢弃原因、标签分布、答案来源）。

清洗规则：文本过短（<10 字）、图片无法读取或过小、同划分内文本重复、**与其他划分文本重复（泄漏，按 test > val > train 优先级保留）**。
若清洗后 val 少于 10 条，会从 train 按标签分层抽 15% 作为 val。

每条样本：

- `images`：图片路径列表（可多图）
- `messages`：system / user / assistant
- `label` / `verdict`：0 真实 / 1 虚假，用于评估
- `meta.answer_source`：`bootstrap_template`（占位模板，没有看图）或 `teacher:<模型名>`（蒸馏）

## 教师推理链

`scripts/generate_reasoning.py` 输出 `data/teacher/answers.jsonl`（通过校验）与 `rejected.jsonl`（含拒绝原因）。
校验：五个小节齐全、结论可解析且与真值一致、不泄露“参考标签”字样。注意这是**标签条件化**的合理化生成，
教师仍可能编造图像细节，建议人工抽检并在报告中给出通过率与幻觉率。

## 可选数据集

```bash
python scripts/prepare_vldbench.py --num-samples 500   # VLDBench 英文样本，未用于正式训练（data/vldbench/，已 .gitignore）
python scripts/prepare_chartqa.py --num-samples 300    # ChartQA 训练子集，正式实验未使用（data/chartqa/）
python scripts/prepare_remmd.py                        # ReMMDBench 中文样本，用于泛化预实验（data/remmd/）
```
