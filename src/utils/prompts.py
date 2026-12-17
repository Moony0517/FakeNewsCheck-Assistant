"""提示词与输出结构约定（核查 / 多图对比 / 通用问答）。"""

from __future__ import annotations

import re
from typing import Optional

SYSTEM_PROMPT = """你是一名多模态虚假新闻核查助手。你会同时阅读新闻文本与配图（或视频帧），
按照事实核查工作流进行结构化推理，最后给出可信度判断。

请始终按以下结构输出（使用中文）：
1. 图像观察：描述图片/视频帧中的关键视觉信息
2. 图文一致性：判断配图与文字声称的事件、人物、地点、时间是否匹配
3. 可疑信号：指出夸张措辞、拼接痕迹、旧图新用、来源不明等风险点（若无明显信号请写“暂未见明显可疑信号”）
4. 推理结论：综合以上证据，给出判断：真实 / 虚假 / 存疑
5. 置信度：0-100 的整数，并一句话说明依据
"""

COMPARE_SYSTEM_PROMPT = """你是一名多模态事实核查助手。用户会提供两张（或多张）声称与同一事件/同一主张相关的图片。
请用中文按以下结构输出：
1. 逐图观察：分别描述每张图的关键视觉要素（人物、场景、文字、天气/光照、时间线索）
2. 跨图一致性：判断这些图片是否可能来自同一事件、同一地点、同一时间
3. 与主张的匹配度：各图是否支持用户给出的主张
4. 推理结论：一致 / 不一致 / 无法判断
5. 置信度：0-100 的整数，并一句话说明依据
"""

GENERAL_SYSTEM_PROMPT = (
    "你是一个多模态视觉-语言助手，可以理解图片、图表、文档截图与视频帧，"
    "请基于图像内容进行准确、分步骤的回答；无法从图中确认的信息请明确说明。"
)

VERDICTS = ("真实", "虚假", "存疑")
SECTION_KEYS = ("图像观察", "图文一致性", "可疑信号", "推理结论", "置信度")

_DEFAULT_QUESTION = "请核查这条新闻图文是否可信，并给出结构化推理过程。"
_USER_TEXT_MARK = "【新闻文本】"
_USER_TAIL_MARK = "请结合配图"


def clean_markdown(text: str) -> str:
    """去掉 Markdown 装饰（加粗/标题/缩进）与“1. 图像观察”之前的开场白，得到纯文本答案。"""
    t = (text or "").replace("**", "").replace("__", "")
    t = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]*", "", t)
    t = re.sub(r"(?m)^[ \t]+", "", t)
    m = re.search(r"(?m)^1[\.、．]\s*图像观察", t)
    if m:
        t = t[m.start():]
    return t.strip()


def build_user_prompt(
    news_text: str,
    question: Optional[str] = None,
    note: Optional[str] = None,
) -> str:
    """构造用户侧核查指令。note 用于说明图像来源（如视频抽帧）。"""
    q = question or _DEFAULT_QUESTION
    tail = "请结合配图（如有多图/视频帧请综合分析）完成核查。"
    if note:
        tail = f"{note}\n{tail}"
    return f"【核查问题】\n{q}\n\n{_USER_TEXT_MARK}\n{news_text.strip()}\n\n{tail}"


def extract_news_text(user_content: str) -> str:
    """build_user_prompt 的逆操作（评估时从 JSONL 还原新闻正文）。"""
    if _USER_TEXT_MARK not in user_content:
        return user_content.strip()
    body = user_content.split(_USER_TEXT_MARK, 1)[1]
    # 以最后一个“请结合配图”作为结尾，避免正文中恰好出现同样的词
    idx = body.rfind(_USER_TAIL_MARK)
    if idx != -1:
        body = body[:idx]
    # 去掉 note 行（视频抽帧说明）
    return re.sub(r"\n+$", "", body).strip()


def build_compare_prompt(claim: str, n_images: int) -> str:
    claim = (claim or "").strip() or "（用户未提供具体主张，请仅判断图片之间是否一致）"
    return (
        f"以下共有 {n_images} 张图片，按上传顺序依次为图1、图2……\n"
        f"【用户主张】\n{claim}\n\n"
        "请判断这些图片是否真的来自同一事件，并说明依据。"
    )


def build_supervised_answer(label: int, news_text: str) -> str:
    """
    【Bootstrap 模板答案】仅用于在没有教师模型标注时跑通流程。

    注意：该模板并未真正“看”图，内容是按标签套的话术，训练在其上的模型
    只会学到格式与标签先验。正式实验请用 scripts/generate_reasoning.py
    调用强 VLM（GPT-4o / Qwen2.5-VL-72B 等）重写，并在 meta.answer_source 中区分。
    label: 0=真实, 1=虚假
    """
    snippet = news_text.strip().replace("\n", " ")
    if len(snippet) > 120:
        snippet = snippet[:120] + "…"

    if label == 0:
        return (
            "1. 图像观察：配图呈现与文本描述相关的场景要素，未见明显拼接或虚假合成痕迹。\n"
            f"2. 图文一致性：图片内容与新闻叙述（摘要：{snippet}）在主题上基本一致，"
            "人物/场景/事件指向未出现明显冲突。\n"
            "3. 可疑信号：暂未见明显可疑信号。\n"
            "4. 推理结论：真实\n"
            "5. 置信度：72。当前判断主要依据图文主题一致性与缺乏伪造迹象；"
            "若缺少权威来源交叉验证，仍建议保留一定不确定性。"
        )

    return (
        "1. 图像观察：配图可能被用于强化夸张叙事，或与文字声称的具体事件关联薄弱。\n"
        f"2. 图文一致性：文字（摘要：{snippet}）存在夸张、绝对化或煽动性表述，"
        "与配图所呈现的可核验事实之间缺乏可靠对应。\n"
        "3. 可疑信号：夸张措辞；图文关联可疑；缺少可核验来源。\n"
        "4. 推理结论：虚假\n"
        "5. 置信度：70。判断主要依据文本可疑信号与图文一致性不足；"
        "最终结论仍需结合外部事实核查与来源追溯。"
    )


# ChartQA 风格的简短作答后缀（评测与混合训练共用）
CHARTQA_SUFFIX = "\n请只用一个数字、单词或短语直接回答，不要解释。"

