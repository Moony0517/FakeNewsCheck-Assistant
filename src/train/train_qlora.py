"""
Qwen2.5-VL QLoRA 指令微调脚本（可运行骨架）。

用法:
  python -m src.train.train_qlora --config configs/train_qlora.yaml

说明:
  - 默认读取 data/instruct/train.jsonl
  - 用 peft + bitsandbytes 做 4bit QLoRA
  - 消融时可改 lora_r / target_modules / 是否训练投影层
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml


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


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_text_supervised_example(item: Dict[str, Any]) -> Dict[str, str]:
    """
    将 messages 压成简单的 prompt/response，便于在环境不完整时做冒烟。
    完整视觉训练请使用下方 train() 中的 VLM 分支。
    """
    msgs = item["messages"]
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    assistant = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
    prompt = f"{system}\n\n{user}"
    return {"prompt": prompt, "response": assistant, "images": item.get("images", [])}


def train(config: Dict[str, Any]) -> None:
    set_seed(int(config.get("seed", 42)))

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    lora_cfg = config["lora"]

    train_path = Path(data_cfg["train_jsonl"])
    if not train_path.exists():
        raise FileNotFoundError(
            f"未找到 {train_path}。请先运行: python scripts/prepare_instruct_data.py"
        )

    raw_items = read_jsonl(train_path)
    if data_cfg.get("max_samples"):
        raw_items = raw_items[: int(data_cfg["max_samples"])]
    print(f"[data] loaded {len(raw_items)} instruct samples from {train_path}")

    import torch
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer,
    )

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    except ImportError:
        from transformers import AutoModelForVision2Seq as ModelCls

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    dtype = torch.bfloat16 if train_cfg.get("bf16", True) else torch.float16
    bnb_config = None
    if model_cfg.get("load_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model_name = model_cfg["name_or_path"]
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = ModelCls.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=True,
        torch_dtype=dtype if bnb_config is None else None,
    )

    if model_cfg.get("load_4bit", True):
        model = prepare_model_for_kbit_training(model)

    # 可选：解冻视觉-语言投影层（课程消融点）
    if model_cfg.get("train_projector", False):
        for name, param in model.named_parameters():
            if "merger" in name or "projector" in name or "mm_projector" in name:
                param.requires_grad = True

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ---- 简化监督数据：先做文本侧 tokenization 冒烟；图像注入可按官方 cookbook 扩展 ----
    # 完整多模态 collator 因 transformers 版本差异较大，这里提供可扩展接口。
    examples = [build_text_supervised_example(x) for x in raw_items]

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            row = self.rows[idx]
            text = row["prompt"] + "\n" + row["response"]
            tok = processor.tokenizer(
                text,
                truncation=True,
                max_length=int(data_cfg.get("max_length", 2048)),
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = tok["input_ids"][0]
            attention_mask = tok["attention_mask"][0]
            labels = input_ids.clone()
            # 简化：整段都计算 loss；后续可 mask 掉 prompt 段
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

    train_ds = _ListDataset(examples)
    output_dir = Path(train_cfg.get("output_dir", "outputs/qwen25vl-qlora"))
    output_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg.get("num_epochs", 1)),
        per_device_train_batch_size=int(train_cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("grad_accum", 8)),
        learning_rate=float(train_cfg.get("lr", 2e-4)),
        logging_steps=int(train_cfg.get("logging_steps", 5)),
        save_steps=int(train_cfg.get("save_steps", 50)),
        save_total_limit=2,
        bf16=bool(train_cfg.get("bf16", True)),
        fp16=bool(train_cfg.get("fp16", False)),
        remove_unused_columns=False,
        report_to=train_cfg.get("report_to", "none"),
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()
    trainer.model.save_pretrained(output_dir / "lora_adapter")
    processor.save_pretrained(output_dir / "lora_adapter")
    print(f"[done] LoRA adapter saved to {output_dir / 'lora_adapter'}")


def parse_args():
    p = argparse.ArgumentParser(description="Qwen2.5-VL QLoRA fine-tuning")
    p.add_argument("--config", type=str, default="configs/train_qlora.yaml")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查配置与数据，不加载大模型",
    )
    return p.parse_args()


def main():
    args = parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        train_path = Path(config["data"]["train_jsonl"])
        n = sum(1 for _ in train_path.open("r", encoding="utf-8")) if train_path.exists() else 0
        print(json.dumps({"ok": True, "train_jsonl": str(train_path), "num_lines": n, "lora_r": config["lora"]["r"]}, ensure_ascii=False, indent=2))
        return
    train(config)


if __name__ == "__main__":
    main()
