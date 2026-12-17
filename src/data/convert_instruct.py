"""二分类样本 → 指令微调 JSONL：清洗、对齐、去重、防泄漏，并可接入教师模型推理链。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

from PIL import Image

from ..utils import images as _images  # noqa: F401  (注册 AVIF 解码器)
from ..utils.prompts import SYSTEM_PROMPT, build_supervised_answer, build_user_prompt
from .scan import SampleRecord, discover_samples

ROOT = Path(__file__).resolve().parents[2]
MIN_TEXT_CHARS = 10
MIN_IMAGE_SIDE = 32
# 优先级：先处理的划分“占有”文本，后处理的划分里重复文本会被丢弃（避免 train/test 泄漏）
SPLIT_PRIORITY = ["test", "val", "train"]


def _relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _text_key(text: str) -> str:
    norm = "".join(text.split())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def _check_image(path: Path) -> Optional[str]:
    """返回 None 表示图片可用，否则返回丢弃原因。"""
    try:
        with Image.open(path) as im:
            im.load()
            if min(im.size) < MIN_IMAGE_SIDE:
                return "image_too_small"
    except Exception:
        return "image_unreadable"
    return None


def load_teacher_answers(path: Optional[str | Path]) -> Dict[str, Dict]:
    """读取 generate_reasoning.py 的输出：{"id","answer","teacher",...} 每行一条。"""
    answers: Dict[str, Dict] = {}
    if not path:
        return answers
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("answer"):
                    answers[row["id"]] = row
    return answers


def sample_to_instruct(
    record: SampleRecord,
    question: Optional[str] = None,
    teacher: Optional[Dict] = None,
) -> Dict:
    news_text = record.read_text()
    if teacher:
        answer = teacher["answer"]
        source = f"teacher:{teacher.get('teacher', 'unknown')}"
    else:
        answer = build_supervised_answer(record.label, news_text)
        source = "bootstrap_template"

    return {
        "id": record.sample_id,
        "images": [_relpath(record.image_path)],
        "label": record.label,
        "verdict": "真实" if record.label == 0 else "虚假",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(news_text, question=question)},
            {"role": "assistant", "content": answer},
        ],
        "meta": {
            "split": record.split,
            "answer_source": source,
            "text_path": _relpath(record.text_path),
        },
    }


def _resplit_val_from_train(
    rows: Dict[str, List[Dict]], ratio: float, seed: int
) -> int:
    """按标签分层，从 train 抽 ratio 比例作为 val（原 val 与 test 高度重复时使用）。"""
    rng = random.Random(seed)
    moved: List[Dict] = []
    for label in (0, 1):
        pool = sorted((r for r in rows["train"] if r["label"] == label), key=lambda r: r["id"])
        rng.shuffle(pool)
        k = max(1, int(round(len(pool) * ratio))) if pool else 0
        moved.extend(pool[:k])
    moved_ids = {r["id"] for r in moved}
    rows["train"] = [r for r in rows["train"] if r["id"] not in moved_ids]
    for r in moved:
        r["meta"]["split"] = "val"
        r["meta"]["resplit_from"] = "train"
    rows["val"] = rows["val"] + moved
    return len(moved)


def convert_all_splits(
    root_dir: str | Path,
    output_dir: str | Path,
    splits: Optional[List[str]] = None,
    answers_path: Optional[str | Path] = None,
    teacher_only: bool = False,
    min_val: int = 10,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Dict]:
    """
    返回每个划分的统计：kept / dropped(原因计数) / answer_source 计数；同时写入 stats.json。

    若清洗后 val 少于 min_val 条（原数据 val 与 test 大量重复），会从 train 分层抽取 val_ratio 作为新 val。
    """
    splits = splits or ["train", "val", "test"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    teacher_answers = load_teacher_answers(answers_path)

    seen_keys: Set[str] = set()
    stats: Dict[str, Dict] = {}
    rows_by_split: Dict[str, List[Dict]] = {s: [] for s in splits}

    ordered = [s for s in SPLIT_PRIORITY if s in splits] + [s for s in splits if s not in SPLIT_PRIORITY]
    for split in ordered:
        if not (Path(root_dir) / split).exists():
            stats[split] = {"kept": 0, "dropped": {}, "answer_source": {}}
            continue

        dropped: Counter = Counter()
        sources: Counter = Counter()
        rows: List[Dict] = []
        split_keys: Set[str] = set()
        for rec in discover_samples(root_dir, split=split):
            text = rec.read_text()
            if len(text) < MIN_TEXT_CHARS:
                dropped["text_too_short"] += 1
                continue
            reason = _check_image(rec.image_path)
            if reason:
                dropped[reason] += 1
                continue
            key = _text_key(text)
            if key in split_keys:
                dropped["duplicate_in_split"] += 1
                continue
            if key in seen_keys:
                dropped["leak_from_other_split"] += 1
                continue
            teacher = teacher_answers.get(rec.sample_id)
            if teacher_only and split != "test" and not teacher:
                dropped["no_teacher_answer"] += 1
                continue
            split_keys.add(key)
            item = sample_to_instruct(rec, teacher=teacher)
            sources[item["meta"]["answer_source"]] += 1
            rows.append(item)

        seen_keys |= split_keys
        rows_by_split[split] = rows
        stats[split] = {"dropped": dict(dropped)}

    if {"train", "val"} <= set(splits) and len(rows_by_split["val"]) < min_val:
        stats["val"]["resplit_from_train"] = _resplit_val_from_train(rows_by_split, val_ratio, seed)

    for split, rows in rows_by_split.items():
        (output_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        stats.setdefault(split, {})
        stats[split]["kept"] = len(rows)
        stats[split]["label_counts"] = dict(Counter(r["label"] for r in rows))
        stats[split]["answer_source"] = dict(Counter(r["meta"]["answer_source"] for r in rows))

    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats
