"""检测指标：F1 / 准确率，以及可靠的结论解析。

约定：label 0=真实, 1=虚假（正类 = 虚假）；预测 -1 = 存疑，None = 解析失败。
存疑 / 解析失败一律按“答错”计入指标（不会被悄悄丢掉而抬高分数），
并单独报告 coverage（给出明确判断的比例）。
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from ..utils.prompts import clean_markdown
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

VERDICT_TO_ID = {"真实": 0, "虚假": 1, "存疑": -1}

_VERDICT_RE = re.compile(r"推理结论\s*[:：]?\s*[-•·*\s]*(真实|虚假|存疑)")
_CONF_RE = re.compile(r"置信度\s*[:：]?\s*[-•·*\s]*(\d{1,3})")


def parse_verdict(text: Optional[str]) -> Optional[int]:
    """解析“推理结论：真实/虚假/存疑”。取最后一次出现；失败返回 None。"""
    if not text:
        return None
    matches = _VERDICT_RE.findall(clean_markdown(text))
    if not matches:
        return None
    return VERDICT_TO_ID[matches[-1]]


def parse_confidence(text: Optional[str]) -> Optional[int]:
    m = _CONF_RE.findall(clean_markdown(text or ""))
    if not m:
        return None
    return max(0, min(100, int(m[-1])))


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[Optional[int]],
) -> Dict[str, float]:
    yt: List[int] = [int(x) for x in y_true]
    raw: List[Optional[int]] = list(y_pred)
    if len(yt) != len(raw):
        raise ValueError("y_true 与 y_pred 长度不一致")
    if not yt:
        return {
            "n": 0, "coverage": 0.0, "accuracy": 0.0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "macro_f1": 0.0,
        }

    decisive = [p in (0, 1) for p in raw]
    # 存疑/解析失败 => 取与真值相反的类别（视为答错）
    yp = [p if d else 1 - t for p, d, t in zip(raw, decisive, yt)]

    return {
        "n": len(yt),
        "coverage": sum(decisive) / len(yt),
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
    }


# ------------------------------------------------------------------ #
# 通用 VQA / ChartQA 指标
# ------------------------------------------------------------------ #
def _to_float(s: str) -> Optional[float]:
    s = s.strip().replace(",", "")
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def relaxed_accuracy(pred: str, targets: Iterable[str], tol: float = 0.05) -> bool:
    """ChartQA 的 relaxed accuracy：数值允许 5% 误差，文本做大小写无关精确匹配。"""
    pred = (pred or "").strip().rstrip(".。")
    for t in targets:
        t = str(t).strip()
        pf, tf = _to_float(pred), _to_float(t)
        if pf is not None and tf is not None:
            if tf == 0:
                if pf == 0:
                    return True
            elif abs(pf - tf) / abs(tf) <= tol:
                return True
        elif pred.lower() == t.lower():
            return True
    return False
