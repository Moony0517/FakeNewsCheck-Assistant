"""
把 ReMMDBench 中文样本转成项目统一的指令 JSONL。

默认只抽出很少的额外测试样本，其余留给以后可能的训练，避免把整批数据都评完。

  python scripts/prepare_remmd.py
  python scripts/prepare_remmd.py --eval-per-class 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.prompts import SYSTEM_PROMPT, build_supervised_answer, build_user_prompt

# True / Mostly True -> 真实；False / Mostly False -> 虚假；Mixture 不进入二分类
REAL_LABELS = {"True", "Mostly True"}
FAKE_LABELS = {"False", "Mostly False"}
MIX_LABELS = {"Mixture"}


def _relpath(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT)).replace("\\", "/")


def _map_label(verdict: str) -> Tuple[int, str]:
    if verdict in REAL_LABELS:
        return 0, "真实"
    if verdict in FAKE_LABELS:
        return 1, "虚假"
    return -1, "存疑"


def _save_images(sample_id: str, images: List[Any], image_dir: Path, max_images: int) -> List[str]:
    paths: List[str] = []
    for i, image in enumerate(images[:max_images], 1):
        out = image_dir / f"{sample_id}_{i:02d}.jpg"
        image.convert("RGB").save(out, format="JPEG", quality=90)
        paths.append(_relpath(out))
    return paths


def _to_record(row: Dict[str, Any], image_paths: List[str], split: str) -> Dict[str, Any]:
    verdict_raw = str(row["verdict"])
    label, verdict = _map_label(verdict_raw)
    news_text = (row.get("text") or "").strip()
    sample_id = f"remmd_zh_{row['sample_id']}"
    assistant = (
        build_supervised_answer(label, news_text)
        if label in (0, 1)
        else "1. 图像观察：待核查。\n2. 图文一致性：待核查。\n3. 可疑信号：待核查。\n4. 推理结论：存疑\n5. 置信度：50。混合样本，仅保留原始标签。"
    )
    return {
        "id": sample_id,
        "images": image_paths,
        "label": label if label in (0, 1) else None,
        "verdict": verdict,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(news_text)},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "source": "ReMMDBench",
            "split": split,
            "language": "zh",
            "raw_verdict": verdict_raw,
            "theme": row.get("theme_category"),
            "image_count_raw": int(row.get("image_count") or len(image_paths)),
            "answer_source": "bootstrap_template",
            "rationale": row.get("rationale") or "",
        },
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-per-class", type=int, default=10, help="额外测试每类抽取条数，默认真实/虚假各 10 条")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=8, help="与推理端最多 8 张图保持一致")
    p.add_argument("--out-dir", default="data/remmd")
    args = p.parse_args()

    from datasets import load_dataset

    out_dir = ROOT / args.out_dir
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载 ReMMDBench ...")
    ds = load_dataset("DDAI-D/ReMMDBench", split="2026")
    zh_rows = [row for row in ds if row.get("language_code") == "zh"]

    real, fake, mixture = [], [], []
    for row in zh_rows:
        verdict = str(row.get("verdict") or "")
        if verdict in REAL_LABELS:
            real.append(row)
        elif verdict in FAKE_LABELS:
            fake.append(row)
        elif verdict in MIX_LABELS:
            mixture.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(real)
    rng.shuffle(fake)
    n = max(1, int(args.eval_per_class))
    if len(real) < n or len(fake) < n:
        raise SystemExit(f"可抽取样本不足：真实 {len(real)}，虚假 {len(fake)}，每类需要 {n}")

    eval_src = real[:n] + fake[:n]
    reserved_src = real[n:] + fake[n:]
    rng.shuffle(eval_src)
    rng.shuffle(reserved_src)

    def convert(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
        out = []
        for row in rows:
            sample_id = f"remmd_zh_{row['sample_id']}"
            images = list(row.get("images") or [])
            paths = _save_images(sample_id, images, image_dir, args.max_images)
            if not paths:
                print(f"[skip] {sample_id} 没有可用图片")
                continue
            out.append(_to_record(row, paths, split))
        return out

    extra_test = convert(eval_src, "extra_test")
    reserved_train = convert(reserved_src, "reserved_train")
    reserved_mixture = convert(mixture, "reserved_mixture")

    _write_jsonl(out_dir / "extra_test.jsonl", extra_test)
    _write_jsonl(out_dir / "reserved_train.jsonl", reserved_train)
    _write_jsonl(out_dir / "reserved_mixture.jsonl", reserved_mixture)

    stats = {
        "source": "DDAI-D/ReMMDBench",
        "language": "zh",
        "seed": args.seed,
        "eval_per_class": n,
        "zh_total": len(zh_rows),
        "raw_verdict_zh": dict(Counter(str(r.get("verdict")) for r in zh_rows)),
        "extra_test": {
            "kept": len(extra_test),
            "label_counts": dict(Counter(r["label"] for r in extra_test)),
            "ids": [r["id"] for r in extra_test],
        },
        "reserved_train": {
            "kept": len(reserved_train),
            "label_counts": dict(Counter(r["label"] for r in reserved_train)),
        },
        "reserved_mixture": {"kept": len(reserved_mixture)},
        "note": "extra_test 只用于额外评测；若之后训练这批数据，不要把 extra_test 再拿去训练。",
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"完成：额外测试 {len(extra_test)} 条 -> {out_dir / 'extra_test.jsonl'}")


if __name__ == "__main__":
    main()
