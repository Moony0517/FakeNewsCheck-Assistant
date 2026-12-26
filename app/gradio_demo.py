"""
Gradio 交互 Demo：图像/多图/视频 + 新闻文本 → 流式结构化核查，支持追问、多图对比、通用图表问答。

一键启动:
  python app/gradio_demo.py                       # mock 模式（无需 GPU / 权重）
  python app/gradio_demo.py --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 避免系统代理 / 遥测导致 Gradio 本地启动失败
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import yaml

from src.inference.assistant import Conversation, FakeNewsVerificationAssistant
from src.utils.images import normalize_gallery
from src.utils.prompts import extract_news_text


# ---------------------------------------------------------------------- #
def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "demo.yaml"
    if cfg_path.is_file():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return {}


def build_assistant(args) -> FakeNewsVerificationAssistant:
    return FakeNewsVerificationAssistant(
        mode=args.mode,
        model_name_or_path=args.model,
        lora_path=args.lora or None,
        load_4bit=not args.no_4bit,
        max_new_tokens=args.max_new_tokens,
        video_num_frames=args.video_frames,
        max_pixels=args.max_pixels,
    )


def load_example() -> Optional[Dict[str, Any]]:
    """从测试集取一条带图样例，供 Demo 一键填充。"""
    p = ROOT / "data" / "instruct" / "test.jsonl"
    if not p.is_file():
        return None
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        item = json.loads(line)
        img = ROOT / item["images"][0]
        if img.is_file():
            user = next(m["content"] for m in item["messages"] if m["role"] == "user")
            return {"text": extract_news_text(user), "image": str(img)}
    return None


# ---------------------------------------------------------------------- #
def make_handlers(assistant: FakeNewsVerificationAssistant):
    def _summary(news_text: str, n_img: int, has_video: bool, question: str) -> str:
        t = news_text.strip().replace("\n", " ")
        t = t if len(t) <= 120 else t[:120] + "…"
        extra = f"{n_img} 张图" + ("＋视频抽帧" if has_video else "")
        return f"**核查请求**（{extra}）\n\n{question}\n\n> {t}"

    def start_verify(news_text, gallery, video, question):
        if not (news_text or "").strip():
            raise gr.Error("请先输入新闻文本（标题或正文）。")
        imgs = normalize_gallery(gallery)
        question = (question or "").strip() or None
        try:
            conv = assistant.prepare_verify(
                news_text, images=imgs, video_path=video, question=question
            )
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"输入处理失败：{e}") from e

        hist: List[dict] = [
            {"role": "user",
             "content": _summary(news_text, len(conv.images), bool(video), question or "这条新闻可信吗？")}
        ]
        yield hist, conv
        try:
            for partial in assistant.stream(conv):
                yield hist + [{"role": "assistant", "content": partial}], conv
            final = partial
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"推理失败：{e}") from e
        yield hist + [{"role": "assistant", "content": final}], conv.add_assistant(final)

    def followup(msg, hist, conv: Optional[Conversation]):
        if conv is None:
            raise gr.Error("请先点击“开始核查”，再进行追问。")
        if not (msg or "").strip():
            yield hist, conv, ""
            return
        hist = list(hist or []) + [{"role": "user", "content": msg}]
        conv2 = conv.add_user(msg)
        yield hist, conv, ""
        try:
            for partial in assistant.stream(conv2):
                yield hist + [{"role": "assistant", "content": partial}], conv, ""
            final = partial
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"推理失败：{e}") from e
        yield hist + [{"role": "assistant", "content": final}], conv2.add_assistant(final), ""

    def compare(img1, img2, img3, claim):
        imgs = [x for x in (img1, img2, img3) if x]
        if len(imgs) < 2:
            raise gr.Error("请至少上传 2 张图片。")
        try:
            conv = assistant.prepare_compare(imgs, claim or "")
            for partial in assistant.stream(conv):
                yield partial
        except gr.Error:
            raise
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"对比失败：{e}") from e

    def general(question, gallery, video):
        if not (question or "").strip():
            raise gr.Error("请输入问题。")
        imgs = normalize_gallery(gallery)
        if not imgs and not video:
            raise gr.Error("请上传至少一张图片或一段视频。")
        try:
            conv = assistant.prepare_general(question, imgs, video)
            for partial in assistant.stream(conv):
                yield partial
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"推理失败：{e}") from e

    return start_verify, followup, compare, general


def _chatbot(**kw):
    try:
        return gr.Chatbot(type="messages", **kw)  # gradio 4/5
    except TypeError:
        return gr.Chatbot(**kw)  # gradio 6 默认即 messages


def build_ui(assistant: FakeNewsVerificationAssistant) -> gr.Blocks:
    start_verify, followup, compare, general = make_handlers(assistant)
    example = load_example()

    if assistant.mode == "mock":
        banner = "🧪 **当前为 mock 模式**：仅演示交互流程（关键词启发式 / 感知哈希），非模型推理。"
    else:
        lora = assistant.lora_path or "无（基座模型）"
        banner = f"🤖 **VLM 模式**：`{assistant.model_name_or_path}` ｜ LoRA：`{lora}`"

    with gr.Blocks(title="多模态虚假新闻核查助手") as demo:
        gr.Markdown(
            "# 多模态虚假新闻核查助手\n"
            "基于视觉-语言模型的可解释核查：支持**多图 / 视频抽帧**，输出**结构化推理链**，可**追问**。\n\n"
            + banner
        )

        with gr.Tab("图文核查"):
            conv_state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=5):
                    news_text = gr.Textbox(label="新闻文本", lines=10, placeholder="粘贴新闻标题/正文…")
                    question = gr.Textbox(label="核查问题（可选）", value="这条新闻可信吗？为什么？")
                    gallery = gr.Gallery(
                        label="配图（可多张，可一次选多张或继续添加）",
                        columns=3, height=240, type="filepath", interactive=True,
                    )
                    video = gr.Video(label="短视频（可选，自动均匀抽帧）")
                    with gr.Row():
                        btn = gr.Button("开始核查", variant="primary")
                        if example:
                            fill = gr.Button("载入样例")
                with gr.Column(scale=6):
                    chat = _chatbot(label="核查过程", height=560)
                    with gr.Row():
                        follow_in = gr.Textbox(
                            label="追问", placeholder="例如：图中哪些细节与文字不符？",
                            scale=5, lines=1,
                        )
                        follow_btn = gr.Button("发送", scale=1)

            btn.click(start_verify, [news_text, gallery, video, question], [chat, conv_state])
            follow_in.submit(followup, [follow_in, chat, conv_state], [chat, conv_state, follow_in])
            follow_btn.click(followup, [follow_in, chat, conv_state], [chat, conv_state, follow_in])
            if example:
                fill.click(lambda: (example["text"], [example["image"]]), None, [news_text, gallery])

        with gr.Tab("多图对比"):
            gr.Markdown("分别上传至少 2 张声称与**同一事件**相关的图片，判断它们是否真的一致。")
            with gr.Row():
                with gr.Column():
                    with gr.Row():
                        cmp_img1 = gr.Image(label="图1", type="filepath", height=220)
                        cmp_img2 = gr.Image(label="图2", type="filepath", height=220)
                    cmp_img3 = gr.Image(label="图3（可选）", type="filepath", height=180)
                    cmp_claim = gr.Textbox(label="相关主张（可选）", lines=3,
                                           placeholder="例如：这些照片均拍摄于 2025 年 6 月洱源地震现场")
                    cmp_btn = gr.Button("对比", variant="primary")
                cmp_out = gr.Markdown(label="对比结果")
            cmp_btn.click(compare, [cmp_img1, cmp_img2, cmp_img3, cmp_claim], cmp_out)

        with gr.Tab("图表/图像问答"):
            gr.Markdown("通用视觉问答（图表理解、文档截图、视频帧推理等），使用无核查人设的通用提示词。")
            with gr.Row():
                with gr.Column():
                    g_q = gr.Textbox(label="问题", lines=3, placeholder="例如：柱状图中 2020 年比 2019 年增长了多少？")
                    g_gallery = gr.Gallery(
                        label="图像（可多张）", columns=3, height=240, type="filepath", interactive=True,
                    )
                    g_video = gr.Video(label="视频（可选）")
                    g_btn = gr.Button("提问", variant="primary")
                g_out = gr.Markdown(label="回答")
            g_btn.click(general, [g_q, g_gallery, g_video], g_out)

    return demo


# ---------------------------------------------------------------------- #
def parse_args():
    cfg = load_config(None)
    srv = cfg.get("server", {})
    p = argparse.ArgumentParser(description="多模态虚假新闻核查助手 Demo")
    p.add_argument("--mode", choices=["mock", "vlm"], default=cfg.get("mode", "mock"))
    p.add_argument("--model", default=cfg.get("model_name_or_path", "Qwen/Qwen2.5-VL-7B-Instruct"))
    p.add_argument("--lora", default=cfg.get("lora_path") or "")
    p.add_argument("--no-4bit", action="store_true", default=not cfg.get("load_4bit", True))
    p.add_argument("--max-new-tokens", type=int, default=cfg.get("max_new_tokens", 512))
    p.add_argument("--max-pixels", type=int, default=cfg.get("max_pixels"))
    p.add_argument("--video-frames", type=int, default=cfg.get("video_num_frames", 6))
    p.add_argument("--host", default=srv.get("host", "127.0.0.1"))
    p.add_argument("--port", type=int, default=srv.get("port", 8787))
    p.add_argument("--share", action="store_true", help="生成 Gradio 公网临时链接")
    return p.parse_args()


def main():
    args = parse_args()
    assistant = build_assistant(args)
    demo = build_ui(assistant)
    demo.queue()
    try:
        demo.launch(server_name=args.host, server_port=args.port, share=args.share, ssr_mode=False)
    except TypeError:
        demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
