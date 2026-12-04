"""
Gradio 交互 Demo：上传图像/视频 + 新闻文本 → 结构化核查回答。

一键启动:
  python app/gradio_demo.py
  或 scripts/start_demo.bat
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

# 避免系统代理 / 遥测导致 Gradio 启动卡住或 startup-events 失败
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from PIL import Image

from src.inference.assistant import FakeNewsVerificationAssistant


def build_assistant(args) -> FakeNewsVerificationAssistant:
    return FakeNewsVerificationAssistant(
        mode=args.mode,
        model_name_or_path=args.model,
        lora_path=args.lora or None,
        load_4bit=not args.no_4bit,
        max_new_tokens=args.max_new_tokens,
        video_num_frames=args.video_frames,
    )


def make_verify_fn(assistant: FakeNewsVerificationAssistant):
    def _verify(
        news_text: str,
        images: Optional[List[Image.Image]],
        video: Optional[str],
        question: str,
    ):
        if not (news_text or "").strip():
            return "请先输入新闻文本（标题或正文）。"
        img_list = images or []
        # Gradio Gallery 可能返回 (path, caption) 或 PIL
        normalized = []
        for item in img_list:
            if item is None:
                continue
            if isinstance(item, Image.Image):
                normalized.append(item)
            elif isinstance(item, (list, tuple)) and item:
                normalized.append(item[0])
            else:
                normalized.append(item)

        return assistant.verify(
            news_text=news_text,
            images=normalized if normalized else None,
            video_path=video,
            question=question.strip() or None,
        )

    return _verify


def build_ui(assistant: FakeNewsVerificationAssistant, server_name: str, server_port: int):
    verify = make_verify_fn(assistant)

    with gr.Blocks(title="多模态虚假新闻核查助手") as demo:
        gr.Markdown(
            """
            # 多模态虚假新闻核查助手
            上传新闻配图（支持多图）或短视频，并粘贴新闻文本，助手将输出**结构化核查推理链**与结论。

            > 默认 `mock` 模式可一键演示全流程；具备 GPU 与权重后可用 `--mode vlm` 切换真实视觉-语言推理。
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                news_text = gr.Textbox(
                    label="新闻文本",
                    lines=12,
                    placeholder="粘贴新闻标题/正文…",
                )
                question = gr.Textbox(
                    label="核查问题（可选）",
                    value="这条新闻可信吗？请给出图文一致性分析与判断依据。",
                )
                images = gr.Gallery(
                    label="配图（可多选）",
                    columns=3,
                    height=280,
                    type="pil",
                )
                video = gr.Video(label="短视频（可选，将自动抽帧）")
                btn = gr.Button("开始核查", variant="primary")
            with gr.Column(scale=1):
                output = gr.Markdown(label="核查结果")

        btn.click(
            fn=verify,
            inputs=[news_text, images, video, question],
            outputs=output,
        )

        gr.Examples(
            examples=[
                [
                    "震惊！某地出现不明飞行物，官方未公布的内部消息称将永久封锁全城，不转不是中国人！",
                    None,
                    None,
                    "这条消息可信吗？为什么？",
                ],
            ],
            inputs=[news_text, images, video, question],
        )

    launch_kwargs = {
        "server_name": server_name,
        "server_port": server_port,
        "share": False,
    }
    # Gradio 新版本对 queue/ssr 行为有差异，尽量保持兼容
    try:
        demo.queue()
    except Exception:
        pass
    try:
        demo.launch(**launch_kwargs, ssr_mode=False)
    except TypeError:
        demo.launch(**launch_kwargs)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["mock", "vlm"], default="mock")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--lora", default="")
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--video-frames", type=int, default=6)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    return p.parse_args()


def main():
    args = parse_args()
    assistant = build_assistant(args)
    build_ui(assistant, server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
