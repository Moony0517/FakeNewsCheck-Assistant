"""将 sample_data 二分类样本转换为指令微调 JSONL（清洗 / 去重 / 防泄漏 / 可接入教师推理链）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.convert_instruct import convert_all_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", default=str(ROOT / "sample_data"), help="原始二分类数据根目录")
    p.add_argument("--out-dir", default=str(ROOT / "data" / "instruct"), help="输出 JSONL 目录")
    p.add_argument(
        "--answers",
        default=None,
        help="generate_reasoning.py 产出的教师推理链 JSONL；提供后 assistant 回答将使用教师答案",
    )
    p.add_argument(
        "--teacher-only",
        action="store_true",
        help="train/val 中丢弃没有教师答案的样本（推荐正式训练时开启）",
    )
    args = p.parse_args()

    stats = convert_all_splits(
        args.raw_root, args.out_dir, answers_path=args.answers, teacher_only=args.teacher_only
    )
    print(json.dumps({"output_dir": args.out_dir, "stats": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
