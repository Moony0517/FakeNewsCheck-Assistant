"""
LLM-as-Judge：用 GPT-4o / 其他 VLM 评估推理链质量。

默认提供可离线运行的规则 Judge；配置 API Key 后可切换到真实评测器。
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional


JUDGE_PROMPT = """你是一名严格的多模态事实核查评测员。请根据【新闻文本】与【助手推理】打分。
评分维度（每项 1-5 分）:
1. evidence_grounding: 是否引用了具体的图文证据而非空泛结论
2. logical_coherence: 推理步骤是否连贯、无明显自相矛盾
3. inconsistency_detection: 是否指出了具体的图文不一致/可疑点（若样本为真实且确实一致，指出“无明显不一致”也可给高分）
4. verdict_alignment: 最终判断是否与推理过程一致

请只输出 JSON:
{{"evidence_grounding":x,"logical_coherence":x,"inconsistency_detection":x,"verdict_alignment":x,"comment":"..."}}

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
) -> Dict[str, Any]:
    """
    backend:
      - rule: 本地启发式（无需 API，便于仓库初始可跑）
      - openai: 调用 OpenAI 兼容接口（需 OPENAI_API_KEY）
    """
    if backend == "openai":
        return _judge_openai(news_text, assistant_output, model=model)
    return _judge_rule(news_text, assistant_output)


def _judge_rule(news_text: str, assistant_output: str) -> Dict[str, Any]:
    text = assistant_output or ""
    has_structure = all(
        k in text for k in ["图像观察", "图文一致性", "可疑信号", "推理结论", "置信度"]
    )
    mentions_evidence = bool(
        re.search(r"(配图|图像|视频帧|人物|场景|拼接|旧图|来源)", text)
    )
    has_verdict = bool(re.search(r"推理结论[:：]\s*(真实|虚假|存疑)", text))
    coherent = has_structure and has_verdict

    def clip(x: int) -> int:
        return max(1, min(5, x))

    scores = {
        "evidence_grounding": clip(4 if mentions_evidence else 2),
        "logical_coherence": clip(5 if coherent else 2),
        "inconsistency_detection": clip(4 if ("可疑" in text or "不一致" in text) else 3),
        "verdict_alignment": clip(5 if has_verdict else 2),
        "comment": "rule-judge: 基于结构完整性与关键词的离线近似评分",
        "backend": "rule",
    }
    scores["overall"] = round(
        sum(scores[k] for k in (
            "evidence_grounding",
            "logical_coherence",
            "inconsistency_detection",
            "verdict_alignment",
        )) / 4.0,
        3,
    )
    return scores


def _judge_openai(news_text: str, assistant_output: str, model: str) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("使用 openai backend 需要设置环境变量 OPENAI_API_KEY")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("请先 pip install openai") from exc

    client = OpenAI(api_key=api_key)
    prompt = JUDGE_PROMPT.format(news_text=news_text, assistant_output=assistant_output)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    content = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        data = json.loads(m.group(0)) if m else {"raw": content}
    data["backend"] = "openai"
    data["model"] = model
    dims = [
        "evidence_grounding",
        "logical_coherence",
        "inconsistency_detection",
        "verdict_alignment",
    ]
    if all(k in data for k in dims):
        data["overall"] = round(sum(float(data[k]) for k in dims) / 4.0, 3)
    return data
