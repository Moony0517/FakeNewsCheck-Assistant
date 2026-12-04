"""多模态虚假新闻核查助手：支持图文 / 多图 / 视频帧。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Union

from PIL import Image

from ..utils.prompts import SYSTEM_PROMPT, build_user_prompt
from ..utils.video import sample_video_frames

PathLike = Union[str, Path]
ImageInput = Union[PathLike, Image.Image]


class FakeNewsVerificationAssistant:
    """
    mode:
      - mock: 无 GPU / 无权重时的可运行模板推理（便于一键 Demo）
      - vlm:  真实 Qwen2.5-VL (+可选 LoRA) 推理
    """

    def __init__(
        self,
        mode: str = "mock",
        model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_path: Optional[str] = None,
        load_4bit: bool = True,
        max_new_tokens: int = 512,
        video_num_frames: int = 6,
    ):
        self.mode = mode
        self.model_name_or_path = model_name_or_path
        self.lora_path = lora_path
        self.load_4bit = load_4bit
        self.max_new_tokens = max_new_tokens
        self.video_num_frames = video_num_frames
        self.model = None
        self.processor = None

        if mode == "vlm":
            from ..models.load_vlm import load_qwen_vl_model

            self.model, self.processor = load_qwen_vl_model(
                model_name_or_path,
                load_4bit=load_4bit,
                lora_path=lora_path,
            )

    def verify(
        self,
        news_text: str,
        images: Optional[Sequence[ImageInput]] = None,
        video_path: Optional[PathLike] = None,
        question: Optional[str] = None,
    ) -> str:
        pil_images = self._collect_images(images=images, video_path=video_path)
        user_prompt = build_user_prompt(news_text, question=question)

        if self.mode == "mock":
            return self._mock_reason(news_text, pil_images, user_prompt)
        return self._vlm_reason(user_prompt, pil_images)

    def chat(
        self,
        message: str,
        history: Optional[List[dict]] = None,
        images: Optional[Sequence[ImageInput]] = None,
        video_path: Optional[PathLike] = None,
    ) -> str:
        """聊天式接口：若尚未提供新闻正文，则把 message 当作核查问题/正文。"""
        return self.verify(
            news_text=message,
            images=images,
            video_path=video_path,
            question="请结合用户输入与配图进行虚假信息核查，并给出结构化推理。",
        )

    # ------------------------------------------------------------------ #
    def _collect_images(
        self,
        images: Optional[Sequence[ImageInput]],
        video_path: Optional[PathLike],
    ) -> List[Image.Image]:
        out: List[Image.Image] = []
        if images:
            root = Path(__file__).resolve().parents[2]
            for item in images:
                if item is None:
                    continue
                if isinstance(item, Image.Image):
                    out.append(item.convert("RGB"))
                else:
                    path = Path(item)
                    if not path.is_file():
                        path = root / path
                    out.append(Image.open(path).convert("RGB"))
        if video_path:
            out.extend(
                sample_video_frames(video_path, num_frames=self.video_num_frames)
            )
        return out

    def _mock_reason(
        self,
        news_text: str,
        images: List[Image.Image],
        user_prompt: str,
    ) -> str:
        """
        启发式模板推理：保证无权重也能演示“助手式”结构化输出。
        正式实验请切换 mode=vlm 并用指令数据微调。
        """
        text = news_text.strip()
        n_img = len(images)
        img_note = (
            f"收到 {n_img} 张图像/视频帧，将作为跨模态证据。"
            if n_img
            else "未提供图像，仅基于文本进行有限核查（置信度会下调）。"
        )

        suspicious_keywords = [
            "震惊", "必看", "不转不是", "立刻转发", "内部消息",
            "官方未公布", "独家爆料", "百分百", "绝对真实",
        ]
        hits = [k for k in suspicious_keywords if k in text]
        absolutist = bool(re.search(r"(一定|绝对|永久|彻底消灭|全网封杀)", text))

        if hits or absolutist:
            verdict = "虚假"
            confidence = 68 if n_img else 58
            signals = []
            if hits:
                signals.append(f"夸张/煽动措辞：{', '.join(hits)}")
            if absolutist:
                signals.append("绝对化表述，缺乏可核验限定")
            if n_img == 0:
                signals.append("缺少配图证据，难以进行图文一致性验证")
            signal_text = "；".join(signals)
            consistency = (
                "文本存在明显传播型虚假信息话术；在缺少权威来源与可定位细节时，"
                "图文一致性不足以支撑其核心声称。"
            )
        else:
            verdict = "存疑" if n_img == 0 else "真实"
            confidence = 55 if n_img == 0 else 66
            signal_text = "暂未见明显可疑信号" if not hits else "；".join(hits)
            consistency = (
                "文本表述相对克制，含有可核对的时间/地点/机构要素的可能性较高；"
                "但仍建议与权威媒体交叉验证。"
            )

        return (
            f"1. 图像观察：{img_note}\n"
            f"2. 图文一致性：{consistency}\n"
            f"3. 可疑信号：{signal_text}\n"
            f"4. 推理结论：{verdict}\n"
            f"5. 置信度：{confidence}。"
            "（当前为 mock 启发式模式，仅用于 Demo/流程联调；"
            "切换 `--mode vlm` 并加载微调权重后可进行真实视觉-语言推理。）\n\n"
            f"——\n用户指令摘要：{user_prompt[:180]}…"
        )

    def _vlm_reason(self, user_prompt: str, images: List[Image.Image]) -> str:
        import torch

        # Qwen2.5-VL 官方推荐的消息格式：content 为 list，含 image/text 段
        content = []
        for _ in images:
            content.append({"type": "image"})
        content.append({"type": "text", "text": user_prompt})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]

        # 优先走 qwen_vl_utils；失败则退化为 processor(text + images)
        try:
            from qwen_vl_utils import process_vision_info

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            # process_vision_info 需要真实 image 对象时，手动注入
            if images and not image_inputs:
                image_inputs = images
            inputs = self.processor(
                text=[text],
                images=image_inputs or None,
                videos=video_inputs or None,
                padding=True,
                return_tensors="pt",
            )
        except Exception:
            prompt = SYSTEM_PROMPT + "\n\n" + user_prompt
            inputs = self.processor(
                text=[prompt],
                images=images or None,
                return_tensors="pt",
                padding=True,
            )

        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        # 仅解码新生成部分
        in_len = inputs["input_ids"].shape[1]
        trimmed = generated[:, in_len:]
        out = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return out[0].strip() if out else ""
