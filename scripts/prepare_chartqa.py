"""
导出一小批 ChartQA 训练样本为同格式 JSONL，用于与核查数据混合训练，缓解灾难性遗忘。

  python scripts/prepare_chartqa.py --num-samples 300
然后在 configs/train_qlora.yaml 中：
  train_jsonl: [data/instruct/train.jsonl, data/chartqa/train.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.prompts import CHARTQA_SUFFIX, GENERAL_SYSTEM_PROMPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="data/chartqa")
    args = p.parse_args()

    from datasets import load_dataset

    out_dir = ROOT / args.out_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    ds = load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=1000).take(args.num_samples)

    rows = []
    for i, ex in enumerate(ds):
        img_path = out_dir / "images" / f"chartqa_{i}.png"
        ex["image"].convert("RGB").save(img_path)
        rows.append(
            {
                "id": f"chartqa_{i}",
                "images": [str(img_path.relative_to(ROOT)).replace("\\", "/")],
                "messages": [
                    {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                    {"role": "user", "content": ex["query"] + CHARTQA_SUFFIX},
                    {"role": "assistant", "content": str(ex["label"][0])},
                ],
                "meta": {"source": "ChartQA", "answer_source": "gold"},
            }
        )
    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"完成：{len(rows)} 条 -> {out_dir / 'train.jsonl'}")


if __name__ == "__main__":
    main()
