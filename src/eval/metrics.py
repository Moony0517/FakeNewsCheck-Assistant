"""检测准确率等基础指标。"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


VERDICT_MAP = {
    "真实": 0,
    "真": 0,
    "real": 0,
    "true": 0,
    "虚假": 1,
    "假": 1,
    "fake": 1,
    "false": 1,
    "存疑": -1,
    "不确定": -1,
    "unknown": -1,
}


def parse_verdict(text: str) -> Optional[int]:
    """从助手输出中解析 真实/虚假/存疑 -> {0,1,-1}。"""
    if not text:
        return None
    # 优先匹配“推理结论：xxx”
    m = re.search(r"推理结论[:：]\s*([真实虚假存疑不确定]+)", text)
    if m:
        key = m.group(1).strip().lower()
        for k, v in VERDICT_MAP.items():
            if k in key:
                return v
    lower = text.lower()
    for k, v in VERDICT_MAP.items():
        if k.lower() in lower:
            return v
    return None


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> Dict[str, float]:
    yt: List[int] = list(y_true)
    yp: List[int] = list(y_pred)
    if not yt:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "n": float(len(yt)),
    }
