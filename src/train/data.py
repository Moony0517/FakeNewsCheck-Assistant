"""多模态 SFT 数据管线：把 messages+images 变成 Qwen2.5-VL 的 (input_ids, pixel_values, labels)。

要点：
  1. 图像通过 {"type": "image"} 占位 + processor(images=...) 真正注入；
  2. 只对 assistant 回答计算 loss（prompt 部分 label=-100）；
  3. 过长样本优先截断新闻正文，而不是截断序列（截断会破坏图像 token）。
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..utils.images import load_image

IGNORE_INDEX = -100
_TEXT_MARK = "【新闻文本】"
_TAIL_MARK = "请结合配图"


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    items = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def load_mixture(paths: Sequence[str | Path] | str | Path, max_samples: Optional[int] = None):
    """读取一个或多个 JSONL（可用于混入 ChartQA 等通用数据以缓解遗忘）。"""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: List[Dict[str, Any]] = []
    for p in paths:
        rows = read_jsonl(p)
        if max_samples:
            rows = rows[: int(max_samples)]
        out.extend(rows)
    return out


def truncate_user_prompt(user: str, max_body_chars: int) -> str:
    """只截断【新闻文本】正文，保留问题与结尾指令。"""
    if _TEXT_MARK not in user:
        return user if len(user) <= max_body_chars else user[:max_body_chars] + "…"
    head, rest = user.split(_TEXT_MARK, 1)
    idx = rest.rfind(_TAIL_MARK)
    body, tail = (rest[:idx], rest[idx:]) if idx != -1 else (rest, "")
    body = body.strip()
    if len(body) > max_body_chars:
        body = body[:max_body_chars] + "…"
    return f"{head}{_TEXT_MARK}\n{body}\n\n{tail}"


def build_chat(system: str, user: str, n_images: int, assistant: Optional[str] = None):
    chat: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {
            "role": "user",
            "content": [{"type": "image"} for _ in range(n_images)]
            + [{"type": "text", "text": user}],
        },
    ]
    if assistant is not None:
        chat.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
    return chat


def mask_prompt_labels(input_ids: List[int], prompt_len: int) -> List[int]:
    labels = list(input_ids)
    for i in range(min(prompt_len, len(labels))):
        labels[i] = IGNORE_INDEX
    return labels


class MultimodalSFTDataset:
    def __init__(
        self,
        items: List[Dict[str, Any]],
        processor,
        max_length: int = 2048,
        max_text_chars: int = 1500,
    ):
        self.items = items
        self.processor = processor
        self.max_length = max_length
        self.max_text_chars = max_text_chars

    def __len__(self) -> int:
        return len(self.items)

    def _encode(self, system, user, assistant, images):
        chat_prompt = build_chat(system, user, len(images))
        chat_full = build_chat(system, user, len(images), assistant)
        prompt_text = self.processor.apply_chat_template(
            chat_prompt, tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template(chat_full, tokenize=False)
        if not full_text.startswith(prompt_text):  # 模板差异兜底
            full_text = prompt_text + assistant + "<|im_end|>\n"

        kw = dict(return_tensors="pt", padding=False)
        enc_full = self.processor(text=[full_text], images=images or None, **kw)
        enc_prompt = self.processor(text=[prompt_text], images=images or None, **kw)
        return enc_full, int(enc_prompt["input_ids"].shape[1])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        item = self.items[idx]
        msgs = item["messages"]
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = next(m["content"] for m in msgs if m["role"] == "user")
        assistant = next(m["content"] for m in msgs if m["role"] == "assistant")
        images = [load_image(p) for p in item.get("images", [])]

        body_chars = self.max_text_chars
        for _ in range(5):
            enc, prompt_len = self._encode(
                system, truncate_user_prompt(user, body_chars), assistant, images
            )
            if enc["input_ids"].shape[1] <= self.max_length:
                break
            body_chars = int(body_chars * 0.6)
        else:
            warnings.warn(
                f"样本 {item.get('id')} 超过 max_length={self.max_length}，已硬截断序列尾部。"
            )

        ids = enc["input_ids"][0][: self.max_length]
        labels = torch.tensor(mask_prompt_labels(ids.tolist(), prompt_len))
        out = {
            "input_ids": ids,
            "attention_mask": enc["attention_mask"][0][: self.max_length],
            "labels": labels,
        }
        if "pixel_values" in enc:
            out["pixel_values"] = enc["pixel_values"]
            out["image_grid_thw"] = enc["image_grid_thw"]
        return out


class SFTCollator:
    """右侧 padding；pixel_values / image_grid_thw 沿第 0 维拼接（Qwen-VL 的约定）。"""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        L = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int):
            return torch.stack(
                [
                    torch.nn.functional.pad(b[key], (0, L - len(b[key])), value=value)
                    for b in batch
                ]
            )

        out = {
            "input_ids": pad("input_ids", self.pad),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_INDEX),
        }
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.cat([b["pixel_values"] for b in batch if "pixel_values" in b])
            out["image_grid_thw"] = torch.cat(
                [b["image_grid_thw"] for b in batch if "image_grid_thw" in b]
            )
        return out
