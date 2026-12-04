"""将二分类样本转换为 LLaVA/Qwen-VL 风格的指令微调 JSONL。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .scan import SampleRecord, discover_samples
from ..utils.prompts import SYSTEM_PROMPT, build_supervised_answer, build_user_prompt


def _relpath(path: Path) -> str:
    """尽量转为相对仓库根目录的路径，便于跨机器复现。"""
    root = Path(__file__).resolve().parents[2]
    try:
        return str(path.resolve().relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def sample_to_instruct(record: SampleRecord, question: Optional[str] = None) -> Dict:
    """单条样本 -> 指令对话格式。"""
    news_text = record.read_text()
    user_content = build_user_prompt(news_text, question=question)
    assistant = build_supervised_answer(record.label, news_text)

    # 采用与常见 VLM SFT 接近的 messages + images 结构
    return {
        "id": record.sample_id,
        "images": [_relpath(record.image_path)],
        "label": record.label,
        "verdict": "真实" if record.label == 0 else "虚假",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "split": record.split,
            "source": "sample_data_bootstrap_template",
            "text_path": _relpath(record.text_path),
        },
    }


def convert_split_to_instruct(
    root_dir: str | Path,
    split: str,
    output_path: str | Path,
) -> int:
    records = discover_samples(root_dir, split=split)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            item = sample_to_instruct(rec)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def convert_all_splits(
    root_dir: str | Path,
    output_dir: str | Path,
    splits: Optional[List[str]] = None,
) -> Dict[str, int]:
    splits = splits or ["train", "val", "test"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, int] = {}
    for split in splits:
        split_path = Path(root_dir) / split
        if not split_path.exists():
            stats[split] = 0
            continue
        out = output_dir / f"{split}.jsonl"
        stats[split] = convert_split_to_instruct(root_dir, split, out)
    return stats
