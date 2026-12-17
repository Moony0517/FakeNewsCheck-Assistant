"""
端到端 CPU 冒烟测试（无需 GPU / 无需下载 7B 权重）。

用 Qwen2.5-VL 的真实 config / tokenizer / processor，缩小维度后随机初始化一个“微型模型”，
把整条链路真实跑一遍：
  1. vlm 推理（含图像注入、流式输出）
  2. LoRA 注入（只挂语言模型，排除视觉塔）+ 可选更新投影层(merger)
  3. 真实 Trainer 训练若干步（含 label 掩码、多模态 collator）
  4. 保存适配器 -> 重新加载 -> 再次推理

输出内容是随机乱码，这是预期的；这里只验证“管线可运行且梯度只流向该流向的参数”。

  python scripts/smoke_tiny_vlm.py [--projector]
国内网络: set HF_ENDPOINT=https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"  # 仅用其 config / tokenizer / processor 文件


def build_tiny(out_dir: Path) -> None:
    from huggingface_hub import snapshot_download
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    src = Path(snapshot_download(BASE, allow_patterns=["*.json", "merges.txt"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != "model.safetensors.index.json":
            shutil.copy(f, out_dir / f.name)

    cfg = Qwen2_5_VLConfig.from_pretrained(src)
    d = cfg.to_dict()
    # transformers>=4.52 把语言模型参数放在 text_config 里；旧版在顶层
    tc = d["text_config"] if "text_config" in d else d
    tc.update(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_window_layers=2,
    )
    if "layer_types" in tc:
        tc["layer_types"] = ["full_attention"] * 2
    for key in ("rope_parameters", "rope_scaling"):
        if isinstance(tc.get(key), dict):
            tc[key]["mrope_section"] = [2, 3, 3]  # 之和 = head_dim/2 = 8
    d["vision_config"].update(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
        out_hidden_size=64, fullatt_block_indexes=[1],
    )
    tiny_cfg = Qwen2_5_VLConfig.from_dict(d)
    model = Qwen2_5_VLForConditionalGeneration(tiny_cfg)
    model.save_pretrained(out_dir)
    print(f"[tiny] params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projector", action="store_true", help="同时训练投影层(merger)")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    tiny = ROOT / "outputs" / "tiny_vlm"
    if not (tiny / "model.safetensors").exists():
        build_tiny(tiny)

    from src.inference.assistant import FakeNewsVerificationAssistant
    from src.train.train_qlora import load_yaml, train

    img = next(json.loads(l) for l in (ROOT / "data/instruct/test.jsonl").open(encoding="utf-8"))["images"][0]

    # 1) 推理
    a = FakeNewsVerificationAssistant(
        mode="vlm", model_name_or_path=str(tiny), load_4bit=False, max_new_tokens=12,
        max_pixels=64 * 28 * 28,
    )
    chunks = list(a.stream(a.prepare_verify("某地发生地震，伤亡情况不明。", images=[img])))
    print(f"[infer] stream chunks={len(chunks)} final_len={len(chunks[-1])}")
    assert chunks, "流式输出为空"
    conv = a.prepare_compare([img, img], "同一事件")
    assert a.run(conv) is not None
    conv = a.prepare_verify("某地发生地震。", images=[img]).add_assistant("x").add_user("追问")
    assert a.run(conv) is not None
    print("[infer] verify / compare / follow-up OK")
    del a

    # 2+3) 训练
    cfg = load_yaml(ROOT / "configs" / "train_qlora.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["model"].update(name_or_path=str(tiny), load_4bit=False, device_map=None,
                        train_projector=args.projector, max_pixels=64 * 28 * 28, min_pixels=16 * 28 * 28)
    cfg["lora"].update(r=4, alpha=8)
    cfg["data"].update(max_samples=4, max_val_samples=2)
    cfg["train"].update(output_dir="outputs/tiny_run", num_epochs=1, grad_accum=1, save_steps=2,
                        logging_steps=1, optim="adamw_torch", precision="fp32")
    out = ROOT / "outputs" / "tiny_run"
    shutil.rmtree(out, ignore_errors=True)
    train(cfg)

    # 4) 重新加载适配器
    a2 = FakeNewsVerificationAssistant(
        mode="vlm", model_name_or_path=str(tiny), lora_path=str(out / "lora_adapter"),
        load_4bit=False, max_new_tokens=8, max_pixels=64 * 28 * 28,
    )
    print("[reload] adapter inference ->", repr(a2.verify("某地发生地震。", images=[img]))[:60])

    saved = [p.name for p in (out / "lora_adapter").iterdir()]
    print("[saved files]", saved)
    from safetensors import safe_open

    with safe_open(str(out / "lora_adapter" / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    n_lora = sum("lora_" in k for k in keys)
    n_vis_lora = sum("lora_" in k and "visual" in k for k in keys)
    n_merger = sum("merger" in k and "lora_" not in k for k in keys)
    print(f"[adapter] tensors={len(keys)} lora={n_lora} lora_on_vision={n_vis_lora} merger_saved={n_merger}")
    assert n_lora > 0 and n_vis_lora == 0, "LoRA 应只挂在语言模型上"
    assert (n_merger > 0) == args.projector, "投影层是否随适配器保存应与 --projector 一致"
    print("SMOKE TEST PASSED")
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
