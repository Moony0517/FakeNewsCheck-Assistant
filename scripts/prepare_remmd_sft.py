"""
把 ReMMDBench 预留中文样本整理成可蒸馏 / 可训练的 train/val。

默认读取 data/remmd/reserved_train.jsonl，绝不使用 extra_test 的 20 条。
同时把 extra_test 的配图数量截到与训练相同的上限，保证评测输入一致。

  python scripts/prepare_remmd_sft.py --max-images 2
  python scripts/prepare_remmd_sft.py --max-images 2 --answers data/teacher_remmd2/answers.jsonl --teacher-only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train.data import read_jsonl, truncate_user_prompt
from src.utils.prompts import SYSTEM_PROMPT, build_supervised_answer, build_user_prompt, extract_news_text

MIN_IMAGE_SIDE = 32


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _keep_image(rel_path: str) -> bool:
    path = ROOT / rel_path
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            return min(im.size) >= MIN_IMAGE_SIDE
    except Exception:
        return False


def _clean_row(row: Dict[str, Any], max_images: int, max_text_chars: int) -> Optional[Dict[str, Any]]:
    images = [p for p in (row.get("images") or []) if _keep_image(p)][:max_images]
    if not images:
        return None
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    news_text = extract_news_text(user)
    label = int(row["label"])
    item = dict(row)
    item["images"] = images
    item["messages"] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": truncate_user_prompt(build_user_prompt(news_text), max_text_chars)},
        {"role": "assistant", "content": build_supervised_answer(label, news_text[:max_text_chars])},
    ]
    meta = dict(row.get("meta") or {})
    meta["answer_source"] = "bootstrap_template"
    meta["n_images_kept"] = len(images)
    item["meta"] = meta
    return item


def _cap_extra_test(max_images: int) -> int:
    extra_path = ROOT / "data" / "remmd" / "extra_test.jsonl"
    full_path = ROOT / "data" / "remmd" / "extra_test_full.jsonl"
    if extra_path.is_file() and not full_path.is_file():
        full_path.write_text(extra_path.read_text(encoding="utf-8"), encoding="utf-8")
    src = full_path if full_path.is_file() else extra_path
    if not src.is_file():
        return 0
    rows = []
    for row in read_jsonl(src):
        item = dict(row)
        images = list(row.get("images") or [])[:max_images]
        item["images"] = images
        meta = dict(row.get("meta") or {})
        meta["n_images_kept"] = len(images)
        item["meta"] = meta
        rows.append(item)
    _write_jsonl(extra_path, rows)
    return len(rows)


def _split(rows: List[Dict[str, Any]], val_ratio: float, seed: int) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    train, val = [], []
    for label in (0, 1):
        pool = [r for r in rows if int(r["label"]) == label]
        rng.shuffle(pool)
        n_val = max(1, int(round(len(pool) * val_ratio))) if pool else 0
        val.extend(pool[:n_val])
        train.extend(pool[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    for r in train:
        r["meta"]["split"] = "train"
    for r in val:
        r["meta"]["split"] = "val"
    return {"train": train, "val": val}


def _load_answers(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    answers: Dict[str, Dict[str, Any]] = {}
    if not path:
        return answers
    p = ROOT / path if not Path(path).is_file() else Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    for row in read_jsonl(p):
        if row.get("answer"):
            answers[row["id"]] = row
    return answers


def _apply_teacher(rows: List[Dict[str, Any]], answers: Dict[str, Dict[str, Any]], teacher_only: bool) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        teacher = answers.get(row["id"])
        if not teacher:
            if teacher_only:
                continue
            out.append(row)
            continue
        item = dict(row)
        messages = [dict(m) for m in row["messages"]]
        for m in messages:
            if m["role"] == "assistant":
                m["content"] = teacher["answer"]
        item["messages"] = messages
        meta = dict(row.get("meta") or {})
        meta["answer_source"] = f"teacher:{teacher.get('teacher', 'unknown')}"
        item["meta"] = meta
        out.append(item)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/remmd/reserved_train.jsonl")
    p.add_argument("--out-dir", default="data/remmd")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=2, help="T4 训练时每条最多保留几张图")
    p.add_argument("--max-text-chars", type=int, default=1500)
    p.add_argument("--answers", default="", help="教师答案 jsonl；提供后写入 train/val")
    p.add_argument("--teacher-only", action="store_true", help="丢弃没有教师答案的样本")
    args = p.parse_args()

    src = ROOT / args.src
    extra_ids = set()
    extra_path = ROOT / "data" / "remmd" / "extra_test.jsonl"
    if extra_path.is_file():
        extra_ids = {r["id"] for r in read_jsonl(extra_path)}

    raw = read_jsonl(src)
    cleaned = []
    dropped = Counter()
    for row in raw:
        if row["id"] in extra_ids:
            dropped["leak_extra_test"] += 1
            continue
        item = _clean_row(row, args.max_images, args.max_text_chars)
        if item is None:
            dropped["no_valid_image"] += 1
            continue
        cleaned.append(item)

    splits = _split(cleaned, args.val_ratio, args.seed)
    answers = _load_answers(args.answers or None)
    if answers:
        splits["train"] = _apply_teacher(splits["train"], answers, args.teacher_only)
        splits["val"] = _apply_teacher(splits["val"], answers, args.teacher_only)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", splits["train"])
    _write_jsonl(out_dir / "val.jsonl", splits["val"])

    stats = {
        "source": str(src.relative_to(ROOT)).replace("\\", "/"),
        "seed": args.seed,
        "max_images": args.max_images,
        "max_text_chars": args.max_text_chars,
        "dropped": dict(dropped),
        "teacher_answers": len(answers),
        "train": {
            "kept": len(splits["train"]),
            "label_counts": dict(Counter(int(r["label"]) for r in splits["train"])),
            "answer_source": dict(Counter(r["meta"]["answer_source"] for r in splits["train"])),
        },
        "val": {
            "kept": len(splits["val"]),
            "label_counts": dict(Counter(int(r["label"]) for r in splits["val"])),
            "answer_source": dict(Counter(r["meta"]["answer_source"] for r in splits["val"])),
        },
        "held_out_extra_test": len(extra_ids),
        "note": "extra_test 的 20 条不会进入 train/val。",
    }
    stats["extra_test_capped"] = _cap_extra_test(args.max_images)
    (out_dir / "sft_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
