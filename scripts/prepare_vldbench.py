"""
从 Hugging Face VLDBench 拉取样本并转为指令微调 JSON。

用法:
  python scripts/prepare_vldbench.py --num-samples 500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.prompts import SYSTEM_PROMPT, build_supervised_answer, build_user_prompt


def prepare(num_samples: int, output_dir: Path) -> None:
    from datasets import load_dataset

    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载 VLDBench ...")
    dataset = load_dataset("vector-institute/VLDBench", split="train")

    processed = []
    for i in range(min(num_samples, len(dataset))):
        item = dataset[i]
        headline = item.get("headline") or ""
        text = item.get("article_text") or ""
        label_raw = str(item.get("multimodal_label") or "").strip()
        image = item.get("image")
        if image is None:
            continue

        image_path = image_dir / f"img_{i}.jpg"
        if isinstance(image, Image.Image):
            image.save(image_path)
        else:
            image_path.write_bytes(image)

        # Unlikely ≈ 虚假, Likely ≈ 真实
        label = 1 if label_raw.lower() == "unlikely" else 0
        news_text = f"{headline}\n{text}".strip()
        record = {
            "id": f"vld_{i}",
            "images": [str(image_path.relative_to(ROOT)).replace("\\", "/")],
            "label": label,
            "verdict": "虚假" if label == 1 else "真实",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(news_text)},
                {
                    "role": "assistant",
                    "content": build_supervised_answer(label, news_text),
                },
            ],
            "meta": {
                "source": "VLDBench",
                "answer_source": "bootstrap_template",
                "multimodal_label": label_raw,
            },
        }
        processed.append(record)
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1} 条...")

    out_jsonl = output_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in processed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"完成：{len(processed)} 条 → {out_jsonl}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "data" / "vldbench"),
    )
    args = parser.parse_args()
    prepare(args.num_samples, Path(args.output_dir))


if __name__ == "__main__":
    main()
