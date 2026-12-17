"""多模态虚假新闻核查助手：图文 / 多图 / 视频抽帧 / 多图对比 / 追问 / 通用图表问答。

两种运行模式：
  - mock: 无 GPU / 无权重时的“可运行占位实现”。核查任务走关键词启发式，多图对比走
          感知哈希。仅用于联调与演示，**其输出不代表模型能力，禁止用于报告中的指标**。
  - vlm:  真实 Qwen2.5-VL（可叠加 QLoRA 适配器），支持流式输出。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from PIL import Image

from ..utils.images import ImageInput, ahash, dhash, hamming, load_image
from ..utils.prompts import (
    COMPARE_SYSTEM_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_compare_prompt,
    build_user_prompt,
)
from ..utils.video import sample_video_frames

PathLike = Union[str, Path]

MOCK_BANNER = "（⚠ 当前为 mock 演示模式：以下为启发式占位输出，非模型推理结果。）"
MAX_IMAGES = 8


@dataclass
class Conversation:
    """一次多轮对话的完整上下文。图像只挂在第一个 user 轮次上。"""

    task: str  # verify | compare | general
    system: str
    turns: List[Dict[str, str]]  # [{"role": "user"|"assistant", "content": str}]
    images: List[Image.Image] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def add_user(self, text: str) -> "Conversation":
        return replace(self, turns=self.turns + [{"role": "user", "content": text}])

    def add_assistant(self, text: str) -> "Conversation":
        return replace(self, turns=self.turns + [{"role": "assistant", "content": text}])


class FakeNewsVerificationAssistant:
    def __init__(
        self,
        mode: str = "mock",
        model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_path: Optional[str] = None,
        load_4bit: bool = True,
        max_new_tokens: int = 512,
        video_num_frames: int = 6,
        max_pixels: Optional[int] = None,
    ):
        if mode not in ("mock", "vlm"):
            raise ValueError("mode 只能是 mock 或 vlm")
        self.mode = mode
        self.model_name_or_path = model_name_or_path
        self.lora_path = lora_path
        self.max_new_tokens = max_new_tokens
        self.video_num_frames = video_num_frames
        self.model = None
        self.processor = None
        self._lock = threading.Lock()  # 单卡串行生成，避免并发请求互相踩显存

        if mode == "vlm":
            from ..models.load_vlm import DEFAULT_MAX_PIXELS, load_qwen_vl_model

            self.model, self.processor = load_qwen_vl_model(
                model_name_or_path,
                load_4bit=load_4bit,
                lora_path=lora_path,
                max_pixels=max_pixels or DEFAULT_MAX_PIXELS,
            )

    # ------------------------------------------------------------------ #
    # 构造对话
    # ------------------------------------------------------------------ #
    def prepare_verify(
        self,
        news_text: str,
        images: Optional[Sequence[ImageInput]] = None,
        video_path: Optional[PathLike] = None,
        question: Optional[str] = None,
    ) -> Conversation:
        pil, note = self._collect_images(images, video_path)
        prompt = build_user_prompt(news_text, question=question, note=note)
        return Conversation(
            task="verify",
            system=SYSTEM_PROMPT,
            turns=[{"role": "user", "content": prompt}],
            images=pil,
            meta={"news_text": news_text, "has_video": bool(video_path)},
        )

    def prepare_compare(
        self,
        images: Sequence[ImageInput],
        claim: str = "",
    ) -> Conversation:
        pil, _ = self._collect_images(images, None)
        if len(pil) < 2:
            raise ValueError("多图对比至少需要 2 张图片")
        return Conversation(
            task="compare",
            system=COMPARE_SYSTEM_PROMPT,
            turns=[{"role": "user", "content": build_compare_prompt(claim, len(pil))}],
            images=pil,
            meta={"claim": claim},
        )

    def prepare_general(
        self,
        question: str,
        images: Optional[Sequence[ImageInput]] = None,
        video_path: Optional[PathLike] = None,
    ) -> Conversation:
        pil, note = self._collect_images(images, video_path)
        q = f"{note}\n{question}" if note else question
        return Conversation(
            task="general",
            system=GENERAL_SYSTEM_PROMPT,
            turns=[{"role": "user", "content": q}],
            images=pil,
        )

    # ------------------------------------------------------------------ #
    # 便捷接口（一次性返回）
    # ------------------------------------------------------------------ #
    def verify(self, news_text, images=None, video_path=None, question=None) -> str:
        return self.run(self.prepare_verify(news_text, images, video_path, question))

    def compare(self, images, claim: str = "") -> str:
        return self.run(self.prepare_compare(images, claim))

    def ask(self, question, images=None, video_path=None) -> str:
        return self.run(self.prepare_general(question, images, video_path))

    def run(self, conv: Conversation) -> str:
        last = ""
        for last in self.stream(conv):
            pass
        return last

    # ------------------------------------------------------------------ #
    # 流式生成：每次 yield 当前累计文本
    # ------------------------------------------------------------------ #
    def stream(self, conv: Conversation) -> Iterator[str]:
        if conv.turns[-1]["role"] != "user":
            raise ValueError("最后一轮必须是 user 消息")
        if self.mode == "mock":
            yield from self._stream_mock(conv)
        else:
            yield from self._stream_vlm(conv)

    # ------------------------------------------------------------------ #
    def _collect_images(self, images, video_path):
        out: List[Image.Image] = [load_image(x) for x in (images or []) if x is not None]
        note = None
        if video_path:
            frames = sample_video_frames(video_path, num_frames=self.video_num_frames)
            out.extend(frames)
            note = f"其中最后 {len(frames)} 张为同一视频按时间顺序均匀抽取的关键帧。"
        if len(out) > MAX_IMAGES:
            out = out[:MAX_IMAGES]
            note = (note + " " if note else "") + f"（图像过多，仅保留前 {MAX_IMAGES} 张。）"
        return out, note

    # ---------------------------- VLM ---------------------------------- #
    def _build_vlm_inputs(self, conv: Conversation):
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": conv.system}]}
        ]
        first_user = True
        for t in conv.turns:
            content: List[Dict[str, str]] = []
            if t["role"] == "user" and first_user:
                content += [{"type": "image"} for _ in conv.images]
                first_user = False
            content.append({"type": "text", "text": t["content"]})
            messages.append({"role": t["role"], "content": content})

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=conv.images or None,
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

    def _stream_vlm(self, conv: Conversation) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        with self._lock:
            inputs = self._build_vlm_inputs(conv)
            streamer = TextIteratorStreamer(
                self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            err: List[BaseException] = []

            def _worker():
                try:
                    import torch

                    with torch.inference_mode():
                        self.model.generate(
                            **inputs,
                            streamer=streamer,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                        )
                except BaseException as e:  # noqa: BLE001
                    err.append(e)
                    streamer.end()

            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            acc = ""
            for piece in streamer:
                acc += piece
                yield acc
            th.join()
            if err:
                raise RuntimeError(f"生成失败: {err[0]}") from err[0]
            if not acc:
                yield ""

    # ---------------------------- mock --------------------------------- #
    def _stream_mock(self, conv: Conversation) -> Iterator[str]:
        if len(conv.turns) > 1:
            text = "mock 模式不支持追问；请使用 `--mode vlm` 加载 Qwen2.5-VL 后再继续对话。"
        elif conv.task == "verify":
            text = self._mock_verify(conv)
        elif conv.task == "compare":
            text = self._mock_compare(conv)
        else:
            text = "mock 模式无法回答通用图像/图表问题；请使用 `--mode vlm`。"
        text = f"{MOCK_BANNER}\n\n{text}"
        # 按行流式输出，演示实时回答的交互形态
        acc = ""
        for line in text.splitlines(keepends=True):
            acc += line
            yield acc

    def _mock_verify(self, conv: Conversation) -> str:
        text = (conv.meta.get("news_text") or "").strip()
        n_img = len(conv.images)
        sizes = "、".join(f"{im.size[0]}×{im.size[1]}" for im in conv.images[:4])
        img_note = (
            f"收到 {n_img} 张图像/视频帧（尺寸：{sizes}），mock 模式不做视觉理解。"
            if n_img
            else "未提供图像，仅基于文本进行有限核查（置信度会下调）。"
        )
        keywords = [
            "震惊", "必看", "不转不是", "立刻转发", "内部消息",
            "官方未公布", "独家爆料", "百分百", "绝对真实",
        ]
        hits = [k for k in keywords if k in text]
        absolutist = bool(re.search(r"(一定|绝对|永久|彻底消灭|全网封杀)", text))

        if hits or absolutist:
            verdict = "虚假"
            confidence = 68 if n_img else 58
            signals = []
            if hits:
                signals.append(f"夸张/煽动措辞：{', '.join(hits)}")
            if absolutist:
                signals.append("绝对化表述，缺乏可核验限定")
            if not n_img:
                signals.append("缺少配图证据，难以进行图文一致性验证")
            signal_text = "；".join(signals)
            consistency = "文本带有典型传播型谣言话术，缺少可定位的时间/地点/来源。"
        else:
            verdict = "存疑"
            confidence = 50
            signal_text = "关键词规则未命中，但这不代表新闻为真"
            consistency = "规则无法判断图文是否一致，建议使用 vlm 模式或人工交叉验证。"

        return (
            f"1. 图像观察：{img_note}\n"
            f"2. 图文一致性：{consistency}\n"
            f"3. 可疑信号：{signal_text}\n"
            f"4. 推理结论：{verdict}\n"
            f"5. 置信度：{confidence}。基于关键词规则，仅供流程联调。"
        )

    def _mock_compare(self, conv: Conversation) -> str:
        imgs = conv.images
        dh = [dhash(i) for i in imgs]
        ah = [ahash(i) for i in imgs]
        lines, dists = [], []
        for i, im in enumerate(imgs, 1):
            lines.append(f"图{i}：尺寸 {im.size[0]}×{im.size[1]}")
        pair_lines = []
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                d = hamming(dh[i], dh[j])
                a = hamming(ah[i], ah[j])
                dists.append(d)
                pair_lines.append(f"图{i+1} vs 图{j+1}：dHash 汉明距离 {d}/64，aHash {a}/64")
        m = min(dists)
        if m <= 10:
            verdict, conf = "一致", 75
            reason = "感知哈希高度接近，疑似同一张图或其重新压缩/裁剪版本。"
        elif m >= 25:
            verdict, conf = "不一致", 65
            reason = "感知哈希差异大，画面内容明显不同。"
        else:
            verdict, conf = "无法判断", 40
            reason = "哈希距离处于中间区间，需要视觉模型语义判断。"
        return (
            "1. 逐图观察：\n   " + "\n   ".join(lines) + "\n"
            "2. 跨图一致性：\n   " + "\n   ".join(pair_lines) + "\n"
            "3. 与主张的匹配度：mock 模式无法理解语义，不评估。\n"
            f"4. 推理结论：{verdict}\n"
            f"5. 置信度：{conf}。{reason}"
        )
