"""将 sample_data 二分类样本转换为指令微调 JSONL。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.convert_instruct import convert_all_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=str,
        default=str(ROOT / "sample_data"),
        help="原始二分类数据根目录",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "data" / "instruct"),
        help="输出 JSONL 目录",
    )
    args = parser.parse_args()

    stats = convert_all_splits(args.raw_root, args.out_dir)
    print(json.dumps({"output_dir": args.out_dir, "stats": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
