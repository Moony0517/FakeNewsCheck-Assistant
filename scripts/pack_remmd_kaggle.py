"""打包 ReMMD 训练/评测所需 jsonl 与图片，供上传到 Kaggle Dataset。"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ids_and_images(jsonl_path: Path):
    images = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            images.extend(row.get("images") or [])
    return images


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="artifacts/remmd_kaggle_data.zip")
    args = p.parse_args()

    needed = [
        ROOT / "data" / "remmd" / "train.jsonl",
        ROOT / "data" / "remmd" / "val.jsonl",
        ROOT / "data" / "remmd" / "extra_test.jsonl",
        ROOT / "data" / "remmd" / "sft_stats.json",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("缺少文件，请先完成蒸馏并合并教师答案：\n" + "\n".join(missing))

    for path in needed[:2]:
        sources = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sources.append((json.loads(line).get("meta") or {}).get("answer_source"))
        if not sources or any(s == "bootstrap_template" for s in sources):
            raise SystemExit(f"{path.name} 仍是模板答案，请先蒸馏并合并教师答案后再打包。")

    image_rels = []
    for path in needed[:3]:
        image_rels.extend(_ids_and_images(path))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in needed:
            zf.write(path, path.relative_to(ROOT).as_posix())
        for rel in sorted(set(image_rels)):
            img = ROOT / rel
            if not img.is_file():
                raise SystemExit(f"缺少图片: {rel}")
            zf.write(img, Path(rel).as_posix())
    print(f"完成：{out}  ({out.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
