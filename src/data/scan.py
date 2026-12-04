"""扫描旧版二分类目录，兼容非标准图片文件名。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".avif"}


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    split: str
    label: int  # 0=真实, 1=虚假
    text_path: Path
    image_path: Path

    def read_text(self) -> str:
        return self.text_path.read_text(encoding="utf-8", errors="ignore").strip()


def discover_samples(
    root_dir: str | Path,
    split: str = "train",
    labels: Iterable[int] = (0, 1),
) -> List[SampleRecord]:
    """
    期望目录：
      {root}/{split}/{0|1}/sample*/text.txt + 任意图片
    """
    root = Path(root_dir)
    split_dir = root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"划分目录不存在: {split_dir}")

    records: List[SampleRecord] = []
    for label in labels:
        label_dir = split_dir / str(label)
        if not label_dir.exists():
            continue
        for sample_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
            text_path = sample_dir / "text.txt"
            image_path = _find_image(sample_dir)
            if not text_path.exists() or image_path is None:
                continue
            records.append(
                SampleRecord(
                    sample_id=f"{split}/{label}/{sample_dir.name}",
                    split=split,
                    label=int(label),
                    text_path=text_path,
                    image_path=image_path,
                )
            )
    return records


def _find_image(sample_dir: Path) -> Optional[Path]:
    """优先 image.jpg，其次任意图片扩展名；容忍文件名空格。"""
    preferred = [
        sample_dir / "image.jpg",
        sample_dir / "image.jpeg",
        sample_dir / "image.png",
        sample_dir / "image .jpg",  # 历史脏数据
    ]
    for p in preferred:
        if p.exists() and p.is_file():
            return p

    candidates = [
        p
        for p in sample_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not candidates:
        return None
    # 优先文件名包含 image 的
    candidates.sort(key=lambda p: (0 if "image" in p.name.lower() else 1, p.name))
    return candidates[0]
