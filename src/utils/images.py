"""图像输入归一化与轻量感知哈希（mock 多图对比使用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Union

from PIL import Image

try:  # 可选：让 PIL 能解码 AVIF（原始数据中存在 .avif 配图）
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
ImageInput = Union[str, Path, Image.Image]


def load_image(item: ImageInput) -> Image.Image:
    """路径（绝对或相对仓库根）/ PIL -> RGB PIL。"""
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    path = Path(item)
    if not path.is_file():
        path = ROOT / path
    with Image.open(path) as im:
        return im.convert("RGB")


def normalize_gallery(items: Iterable[Any]) -> List[ImageInput]:
    """兼容 Gradio Gallery 的多种返回：PIL / 路径 / (图, 说明) 元组。"""
    out: List[ImageInput] = []
    for it in items or []:
        if it is None:
            continue
        if isinstance(it, (list, tuple)):
            if not it:
                continue
            it = it[0]
        if hasattr(it, "name") and not isinstance(it, (str, Path, Image.Image)):
            it = it.name  # tempfile-like
        out.append(it)
    return out


def dhash(img: Image.Image, size: int = 8) -> int:
    """差值哈希（对缩放/轻微压缩鲁棒）。"""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            left, right = px[r * (size + 1) + c], px[r * (size + 1) + c + 1]
            bits = (bits << 1) | int(left > right)
    return bits


def ahash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    px = list(g.getdata())
    avg = sum(px) / len(px)
    bits = 0
    for p in px:
        bits = (bits << 1) | int(p > avg)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
