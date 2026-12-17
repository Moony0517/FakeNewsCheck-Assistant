"""
LLM-as-Judge：用 GPT-4o / Qwen2.5-VL-72B 等 VLM 评估推理链质量（评测员能看到图片）。

backend:
  - openai: 任意 OpenAI 兼容接口（OPENAI_API_KEY，可选 OPENAI_BASE_URL）。**报告中的推理质量分应使用它**。
  - rule:   离线“格式检查”，只看小节是否齐全、结论是否可解析，**不衡量推理质量**，仅用于流程联调。
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from ..utils.images import load_image
from ..utils.prompts import SECTION_KEYS
from .metrics import parse_verdict

DIMS = ["evidence_grounding", "logical_coherence", "inconsistency_detection", "verdict_alignment"]

JUDGE_PROMPT = """你是一名严格的多模态事实核查评测员。请结合【配图】（如提供）、【新闻文本】与【助手推理】打分。
{reference}
评分维度（每项 1-5 分，5 最好）:
1. evidence_grounding: 助手引用的图像/文本证据是否真实存在于配图与文本中（编造图中不存在的细节应给 1-2 分），而非空泛结论
2. logical_coherence: 推理步骤是否连贯、无自相矛盾
3. inconsistency_detection: 是否准确指出了具体的图文不一致/可疑点（样本确实一致时，指出“无明显不一致”也可给高分）
4. verdict_alignment: 最终判断是否与其推理过程一致

请只输出 JSON:
{{"evidence_grounding":x,"logical_coherence":x,"inconsistency_detection":x,"verdict_alignment":x,"comment":"一句话理由"}}

【新闻文本】
{news_text}

【助手推理】
{assistant_output}
"""


def judge_reasoning(
    news_text: str,
    assistant_output: str,
    *,
    backend: str = "rule",
    model: str = "gpt-4o",
    images: Optional[Sequence[str]] = None,
    reference_label: Optional[int] = None,
) -> Dict[str, Any]:
    if backend == "rule":
        return _judge_rule(assistant_output)
    if backend == "openai":
        return _judge_openai(news_text, assistant_output, model, images or [], reference_label)
    raise ValueError(f"未知 judge backend: {backend}")


def _judge_rule(assistant_output: str) -> Dict[str, Any]:
    text = assistant_output or ""
    has_sections = sum(k in text for k in SECTION_KEYS) / len(SECTION_KEYS)
    has_verdict = parse_verdict(text) is not None
    fmt = round(1 + 4 * has_sections * (1.0 if has_verdict else 0.6), 3)
    return {
        "overall": fmt,
        "format_score": fmt,
        "comment": "rule-judge: 仅检查输出格式，不代表推理质量",
        "backend": "rule",
    }


def _img_part(path: str, max_side: int = 1024) -> Dict[str, Any]:
    img = load_image(path)
    s = min(1.0, max_side / max(img.size))
    if s < 1.0:
        img = img.resize((int(img.size[0] * s), int(img.size[1] * s)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _judge_openai(
    news_text: str,
    assistant_output: str,
    model: str,
    images: List[str],
    reference_label: Optional[int],
) -> Dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("使用 openai backend 需要设置环境变量 OPENAI_API_KEY")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("请先 pip install openai") from exc

    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=90.0, max_retries=2)
    reference = ""
    if reference_label is not None:
        truth = "真实" if int(reference_label) == 0 else "虚假"
        reference = f"【权威核查结果（助手不可见）】该新闻图文实际为：{truth}。\n"
    prompt = JUDGE_PROMPT.format(
        reference=reference, news_text=news_text, assistant_output=assistant_output
    )
    content: List[Dict[str, Any]] = [_img_part(p) for p in images]
    content.append({"type": "text", "text": prompt})

    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}], temperature=0
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {"raw": raw}
    data["backend"], data["model"] = "openai", model
    if all(k in data for k in DIMS):
        data["overall"] = round(sum(float(data[k]) for k in DIMS) / len(DIMS), 3)
    else:
        data["overall"] = None
    return data
