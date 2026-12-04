"""视频帧采样工具，满足课程对视频输入的基本要求。"""

from __future__ import annotations

from pathlib import Path
from typing import List

from PIL import Image


def sample_video_frames(
    video_path: str | Path,
    num_frames: int = 8,
    max_side: int = 1280,
) -> List[Image.Image]:
    """
    从视频均匀采样若干帧。

    优先使用 torchvision.io.read_video；若不可用则回退到 imageio。
    返回 RGB PIL Image 列表。
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"视频不存在: {video_path}")
    if num_frames < 1:
        raise ValueError("num_frames 必须 >= 1")

    frames = _read_frames(video_path)
    if not frames:
        raise RuntimeError(f"未能从视频读取到帧: {video_path}")

    indices = _uniform_indices(len(frames), num_frames)
    sampled = [frames[i] for i in indices]
    return [_maybe_resize(img, max_side) for img in sampled]


def _uniform_indices(total: int, k: int) -> List[int]:
    if total <= k:
        return list(range(total))
    if k == 1:
        return [total // 2]
    step = (total - 1) / (k - 1)
    return [int(round(i * step)) for i in range(k)]


def _maybe_resize(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return img
    nw, nh = int(w * scale), int(h * scale)
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def _read_frames(video_path: Path) -> List[Image.Image]:
    # 尝试 torchvision
    try:
        from torchvision.io import read_video

        video, _, _ = read_video(str(video_path), pts_unit="sec")
        # video: (T, H, W, C) uint8
        out = []
        for i in range(video.shape[0]):
            arr = video[i].numpy()
            out.append(Image.fromarray(arr).convert("RGB"))
        if out:
            return out
    except Exception:
        pass

    # 回退 imageio
    try:
        import imageio.v3 as iio

        out = []
        for frame in iio.imiter(video_path):
            out.append(Image.fromarray(frame).convert("RGB"))
        return out
    except Exception as exc:
        raise RuntimeError(
            "无法读取视频。请安装 torchvision 或 imageio[ffmpeg]。"
        ) from exc
