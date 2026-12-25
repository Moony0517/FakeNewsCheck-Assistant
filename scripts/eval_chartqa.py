"""
ChartQA 子集评测（relaxed accuracy），用于：
  1) 报告标准基准分数；
  2) 检查核查微调是否造成通用图表理解能力遗忘（对比基座与微调模型）。

  python scripts/eval_chartqa.py --mode vlm --tag base3b --num-samples 100
  python scripts/eval_chartqa.py --mode vlm --tag r32 --lora outputs/ablation/r32/lora_adapter --num-samples 100

国内网络可先: set HF_ENDPOINT=https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import relaxed_accuracy
from src.inference.assistant import FakeNewsVerificationAssistant
from src.utils.prompts import CHARTQA_SUFFIX


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["mock", "vlm"], default="vlm")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--lora", default=None)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--max-pixels", type=int, default=301056, help="需与训练时一致")
    p.add_argument("--num-samples", type=int, default=100, help="子集大小；报告可用 100~200")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="base")
    args = p.parse_args()

    from datasets import load_dataset

    ds = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=500).take(args.num_samples)

    asst = FakeNewsVerificationAssistant(
        mode=args.mode, model_name_or_path=args.model, lora_path=args.lora,
        load_4bit=not args.no_4bit, max_new_tokens=32, max_pixels=args.max_pixels,
    )

    rows, correct = [], {"human": [0, 0], "machine": [0, 0]}
    for i, ex in enumerate(ds, 1):
        out = asst.ask(ex["query"] + CHARTQA_SUFFIX, images=[ex["image"]]).strip()
        if args.mode == "mock":
            out = ""
        ok = relaxed_accuracy(out, ex["label"])
        src = "human" if ex.get("human_or_machine", 0) == 0 else "machine"
        correct[src][0] += int(ok)
        correct[src][1] += 1
        rows.append({"q": ex["query"], "gold": ex["label"], "pred": out, "ok": ok, "src": src})
        print(f"[{i}] ok={ok} pred={out!r} gold={ex['label']}")

    total_ok = sum(v[0] for v in correct.values())
    total = sum(v[1] for v in correct.values())
    res = {
        "benchmark": "ChartQA(test subset, shuffled)",
        "relaxed_accuracy": total_ok / max(1, total),
        "n": total,
        "by_source": {k: (v[0] / v[1] if v[1] else None) for k, v in correct.items()},
        "model": args.model, "lora": args.lora, "mode": args.mode,
    }
    if args.mode == "mock":
        res["WARNING"] = "mock 模式无法回答图表问题，结果无意义"
    out_dir = ROOT / "outputs" / "eval" / f"chartqa_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
