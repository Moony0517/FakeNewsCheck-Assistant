"""
Qwen2.5-VL QLoRA 指令微调（真实多模态：图像注入 + 仅对助手回答计算 loss）。

用法:
  python -m src.train.train_qlora --config configs/train_qlora.yaml
  python -m src.train.train_qlora --config configs/train_qlora.yaml --dry-run   # 无需 GPU：校验数据与编码
  # 消融：命令行覆盖
  python -m src.train.train_qlora --lora-r 32 --train-projector --output-dir outputs/r32_proj

课程消融点：LoRA 秩（--lora-r）、是否更新投影层（--train-projector）、训练数据（data.train_jsonl 可混入多个文件）。
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .data import MultimodalSFTDataset, SFTCollator, load_mixture

ROOT = Path(__file__).resolve().parents[2]
LLM_LINEARS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _silence_incompatible_torchao() -> None:
    """Kaggle 等环境常预装旧 torchao；新版 peft 会在检查时直接 raise，而不是返回 False。"""
    try:
        import peft.import_utils as iu

        if getattr(iu.is_torchao_available, "_fakenews_patched", False):
            return

        def _safe() -> bool:
            try:
                from importlib.metadata import version

                from packaging.version import Version

                return Version(version("torchao")) >= Version("0.16.0")
            except Exception:
                return False

        _safe._fakenews_patched = True  # type: ignore[attr-defined]
        iu.is_torchao_available = _safe
    except Exception:
        pass


def llm_only_target_regex(names: List[str]) -> str:
    """只给语言模型部分挂 LoRA（Qwen2.5-VL 视觉塔的 MLP 也叫 gate_proj/up_proj/down_proj，需排除）。"""
    alt = "|".join(re.escape(n) for n in names)
    return rf"^(?!.*visual)(?!.*vision).*\.({alt})$"


def resolve_precision(train_cfg: Dict[str, Any]):
    import torch

    from ..models.load_vlm import native_bf16

    p = str(train_cfg.get("precision", "auto")).lower()
    if p == "auto":
        if not torch.cuda.is_available():
            p = "fp32"  # 仅用于 CPU 冒烟测试
        elif native_bf16():
            p = "bf16"
        else:
            p = "fp16"
    return p, {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[p]


def _resolve_paths(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    return [str(p if Path(p).is_absolute() else ROOT / p) for p in paths]


def apply_overrides(cfg: Dict[str, Any], args) -> Dict[str, Any]:
    if args.lora_r is not None:
        cfg["lora"]["r"] = args.lora_r
        cfg["lora"]["alpha"] = args.lora_alpha or 2 * args.lora_r
    if args.train_projector:
        cfg["model"]["train_projector"] = True
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir
    if args.num_epochs:
        cfg["train"]["num_epochs"] = args.num_epochs
    if args.model:
        cfg["model"]["name_or_path"] = args.model
    if args.max_samples:
        cfg["data"]["max_samples"] = args.max_samples
    if args.max_pixels:
        cfg["model"]["max_pixels"] = args.max_pixels
    return cfg


def build_datasets(cfg: Dict[str, Any], processor):
    d = cfg["data"]
    kw = dict(max_length=int(d.get("max_length", 2048)), max_text_chars=int(d.get("max_text_chars", 1500)))
    train_items = load_mixture(_resolve_paths(d["train_jsonl"]), d.get("max_samples"))
    train_ds = MultimodalSFTDataset(train_items, processor, **kw)
    val_ds = None
    if d.get("val_jsonl") and Path(_resolve_paths(d["val_jsonl"])[0]).is_file():
        val_items = load_mixture(_resolve_paths(d["val_jsonl"]), d.get("max_val_samples", 64))
        val_ds = MultimodalSFTDataset(val_items, processor, **kw)
    return train_ds, val_ds


def dry_run(cfg: Dict[str, Any]) -> None:
    """不加载大模型：检查数据、图像、编码长度与监督 token 比例。"""
    from ..models.load_vlm import load_processor

    m = cfg["model"]
    processor = load_processor(
        m["name_or_path"],
        int(m.get("min_pixels", 256 * 28 * 28)),
        int(m.get("max_pixels", 768 * 28 * 28)),
    )
    train_ds, val_ds = build_datasets(cfg, processor)
    n = min(len(train_ds), 3)
    stats = []
    for i in range(n):
        s = train_ds[i]
        sup = int((s["labels"] != -100).sum())
        stats.append(
            {
                "idx": i,
                "seq_len": int(len(s["input_ids"])),
                "supervised_tokens": sup,
                "image_grid_thw": s["image_grid_thw"].tolist() if "image_grid_thw" in s else None,
            }
        )
    batch = SFTCollator(processor.tokenizer.pad_token_id or 0)([train_ds[i] for i in range(n)])
    print(
        json.dumps(
            {
                "ok": True,
                "train_size": len(train_ds),
                "val_size": len(val_ds) if val_ds else 0,
                "lora_r": cfg["lora"]["r"],
                "train_projector": cfg["model"].get("train_projector", False),
                "samples": stats,
                "batch_shapes": {k: list(v.shape) for k, v in batch.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if n:
        s = train_ds[0]
        shown = [t for t, l in zip(s["input_ids"].tolist(), s["labels"].tolist()) if l != -100]
        print("[supervised text preview]\n" + processor.tokenizer.decode(shown)[:400])


def train(cfg: Dict[str, Any]) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    from ..models.load_vlm import (
        build_bnb_config,
        dtype_kwarg,
        get_model_class,
        load_processor,
    )

    set_seed(int(cfg.get("seed", 42)))
    m, l, t = cfg["model"], cfg["lora"], cfg["train"]
    precision, dtype = resolve_precision(t)
    use_4bit = bool(m.get("load_4bit", True))
    train_projector = bool(m.get("train_projector", False))
    # 4bit 下 merger 仍常被量化；PEFT modules_to_save 无法对其开梯度。
    # 3B fp16 在 T4 16GB 可跑，投影层消融改用非量化加载。
    if train_projector and use_4bit:
        print("[projector] 训练投影层时禁用 4bit，改用 fp16/bf16 全量加载")
        use_4bit = False

    processor = load_processor(
        m["name_or_path"],
        int(m.get("min_pixels", 256 * 28 * 28)),
        int(m.get("max_pixels", 768 * 28 * 28)),
    )
    train_ds, val_ds = build_datasets(cfg, processor)
    print(f"[data] train={len(train_ds)} val={len(val_ds) if val_ds else 0} precision={precision} 4bit={use_4bit}")

    kwargs: Dict[str, Any] = {"device_map": m.get("device_map", "auto"), **dtype_kwarg(dtype)}
    if use_4bit:
        kwargs["quantization_config"] = build_bnb_config(dtype)
    model = get_model_class().from_pretrained(m["name_or_path"], **kwargs)
    model.config.use_cache = False

    gc_kwargs = {"use_reentrant": False}
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kwargs
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=int(l.get("r", 16)),
        lora_alpha=int(l.get("alpha", 32)),
        lora_dropout=float(l.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=llm_only_target_regex(l.get("target_modules", LLM_LINEARS)),
        # 投影层（Qwen2.5-VL 中名为 merger）整体训练并随适配器一并保存
        modules_to_save=["merger"] if train_projector else None,
    )
    _silence_incompatible_torchao()
    model = get_peft_model(model, peft_config)
    # fp16 AMP 的 GradScaler 不能 unscale fp16 梯度，可训练参数（LoRA / merger 副本）须为 fp32
    for p_ in model.parameters():
        if p_.requires_grad and p_.dtype in (torch.float16, torch.bfloat16):
            p_.data = p_.data.float()
    model.print_trainable_parameters()

    out_dir = Path(t.get("output_dir", "outputs/qwen25vl-qlora"))
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    has_val = val_ds is not None and len(val_ds) > 0
    warmup = float(t.get("warmup_ratio", 0.03))
    # transformers 5.x 移除了 warmup_ratio（warmup_steps 的小数即比例）
    fields = set(TrainingArguments.__dataclass_fields__)
    warmup_kw = {"warmup_ratio": warmup} if "warmup_ratio" in fields else {"warmup_steps": warmup}
    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=float(t.get("num_epochs", 1)),
        per_device_train_batch_size=int(t.get("batch_size", 1)),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(t.get("grad_accum", 8)),
        learning_rate=float(t.get("lr", 2e-4)),
        lr_scheduler_type="cosine",
        **warmup_kw,
        logging_steps=int(t.get("logging_steps", 5)),
        save_steps=int(t.get("save_steps", 50)),
        eval_strategy="steps" if has_val else "no",
        eval_steps=int(t.get("save_steps", 50)) if has_val else None,
        save_total_limit=2,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=False,  # 已手动开启
        remove_unused_columns=False,
        dataloader_num_workers=int(t.get("num_workers", 0)),
        report_to=t.get("report_to", "none"),
        optim=t.get("optim", "paged_adamw_8bit" if use_4bit else "adamw_torch"),
        seed=int(cfg.get("seed", 42)),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if has_val else None,
        data_collator=SFTCollator(processor.tokenizer.pad_token_id or 0),
    )
    trainer.train()

    adapter_dir = out_dir / "lora_adapter"
    trainer.model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    (out_dir / "train_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    if trainer.state.log_history:
        (out_dir / "log_history.json").write_text(
            json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"[done] LoRA adapter saved to {adapter_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Qwen2.5-VL QLoRA fine-tuning")
    p.add_argument("--config", default=str(ROOT / "configs" / "train_qlora.yaml"))
    p.add_argument("--dry-run", action="store_true", help="只校验配置/数据/编码，不加载大模型")
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--train-projector", action="store_true")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--num-epochs", type=float, default=None)
    p.add_argument("--max-pixels", type=int, default=None, help="单图像素上限，显存紧张时调小")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = apply_overrides(load_yaml(args.config), args)
    if args.dry_run:
        dry_run(cfg)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
