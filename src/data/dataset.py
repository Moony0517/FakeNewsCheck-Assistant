"""指令微调 Dataset（Qwen2.5-VL / LLaVA 通用 JSONL）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from torch.utils.data import Dataset


class InstructJsonlDataset(Dataset):
    """读取 convert_instruct 产出的 JSONL。"""

    def __init__(self, jsonl_path: str | Path):
        self.path = Path(jsonl_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.items: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        root = Path(__file__).resolve().parents[2]
        images = []
        for p in item.get("images", []):
            path = Path(p)
            if not path.is_file():
                path = root / p
            img = Image.open(path).convert("RGB")
            images.append(img)
        return {
            "id": item.get("id"),
            "messages": item["messages"],
            "images": images,
            "label": item.get("label"),
            "verdict": item.get("verdict"),
        }
