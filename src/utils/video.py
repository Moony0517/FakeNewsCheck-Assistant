"""视频帧均匀采样（只解码需要的帧，避免长视频一次性读入内存）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

from PIL import Image


def sample_video_frames(
    video_path: str | Path,
    num_frames: int = 8,
    max_side: int = 1280,
) -> List[Image.Image]:
    """从视频均匀采样 num_frames 帧，返回 RGB PIL 列表（按时间顺序）。"""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"视频不存在: {video_path}")
    if num_frames < 1:
        raise ValueError("num_frames 必须 >= 1")

    try:
        import imageio
    except ImportError as exc:  # pragma: no cover
        raise ImportError("读取视频需要: pip install imageio imageio-ffmpeg") from exc

    frames = _sample_random_access(imageio, video_path, num_frames)
    if not frames:
        frames = _sample_streaming(imageio, video_path, num_frames)
    if not frames:
        raise RuntimeError(f"未能从视频读取到帧: {video_path}")
    return [_maybe_resize(img, max_side) for img in frames]


def uniform_indices(total: int, k: int) -> List[int]:
    """在 [0, total) 内取 k 个均匀分布（取区间中点）的下标。"""
    if total <= 0:
        return []
    if total <= k:
        return list(range(total))
    return [min(total - 1, int((i + 0.5) * total / k)) for i in range(k)]


def _maybe_resize(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return img
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)


def _sample_random_access(imageio, path: Path, k: int) -> List[Image.Image]:
    try:
        reader = imageio.get_reader(str(path), "ffmpeg")
    except Exception:
        return []
    try:
        total = None
        try:
            n = reader.count_frames()
            if isinstance(n, int) and 0 < n < 10**8:
                total = n
        except Exception:
            pass
        if total is None:
            meta = reader.get_meta_data()
            fps, dur = meta.get("fps"), meta.get("duration")
            if fps and dur and math.isfinite(fps * dur):
                total = int(fps * dur)
        if not total:
            return []
        out: List[Image.Image] = []
        for i in uniform_indices(total, k):
            try:
                out.append(Image.fromarray(reader.get_data(i)).convert("RGB"))
            except Exception:
                continue
        return out
    except Exception:
        return []
    finally:
        reader.close()


def _sample_streaming(imageio, path: Path, k: int) -> List[Image.Image]:
    """两遍流式扫描：第一遍计数，第二遍只保留目标帧。"""
    import imageio.v3 as iio

    try:
        total = sum(1 for _ in iio.imiter(path))
        wanted = set(uniform_indices(total, k))
        out = []
        for i, frame in enumerate(iio.imiter(path)):
            if i in wanted:
                out.append(Image.fromarray(frame).convert("RGB"))
        return out
    except Exception as exc:
        raise RuntimeError("无法读取视频，请安装 imageio-ffmpeg") from exc
