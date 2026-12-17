"""
测试集评估：检测 F1/准确率 + LLM-as-Judge 推理质量。

示例:
  # 零样本基座
  python scripts/run_eval.py --mode vlm --tag zeroshot --judge openai
  # 微调后
  python scripts/run_eval.py --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter --tag r16 --judge openai
  # 流程联调（mock 指标无意义）
  python scripts/run_eval.py --mode mock --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.llm_judge import judge_reasoning
from src.eval.metrics import compute_classification_metrics, parse_confidence, parse_verdict
from src.inference.assistant import FakeNewsVerificationAssistant
from src.train.data import read_jsonl
from src.utils.prompts import extract_news_text


FORMAT_HINT_QUESTION = (
    "请核查这条新闻图文是否可信，并给出结构化推理过程。"
    "必须严格按 1~5 点输出：第4点“推理结论：”后面只能写“真实”“虚假”“存疑”三者之一，不要写别的描述；"
    "第5点“置信度：”后面写一个 0-100 的整数，再加一句依据。"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    p.add_argument("--mode", choices=["mock", "vlm"], default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--lora", default=None)
    p.add_argument("--judge", choices=["rule", "openai"], default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--max-pixels", type=int, default=None, help="需与训练时一致")
    p.add_argument("--test-jsonl", default=None)
    p.add_argument("--tag", default="default", help="结果输出到 outputs/eval/<tag>/")
    p.add_argument("--limit", type=int, default=0, help="最多评估样本数，0=全部")
    p.add_argument("--format-hint", action="store_true", help="在问题里强调：第4点只能写 真实/虚假/存疑（公平的零样本提示词基线）")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    a = cfg["assistant"]
    mode = args.mode or a.get("mode", "mock")
    judge_backend = args.judge or cfg.get("judge", {}).get("backend", "rule")
    judge_model = args.judge_model or cfg.get("judge", {}).get("model", "gpt-4o")
    test_path = ROOT / (args.test_jsonl or cfg["data"]["test_jsonl"])
    if not test_path.exists():
        sys.exit(f"缺少 {test_path}，请先运行 scripts/prepare_instruct_data.py")

    items = read_jsonl(test_path)
    if args.limit:
        items = items[: args.limit]

    assistant = FakeNewsVerificationAssistant(
        mode=mode,
        model_name_or_path=args.model or a.get("model_name_or_path", "Qwen/Qwen2.5-VL-7B-Instruct"),
        lora_path=args.lora or a.get("lora_path"),
        load_4bit=a.get("load_4bit", True),
        max_new_tokens=a.get("max_new_tokens", 512),
        max_pixels=args.max_pixels or a.get("max_pixels"),
    )

    y_true, y_pred, judge_scores, predictions = [], [], [], []
    n_err = 0
    for i, item in enumerate(items, 1):
        user = next(m["content"] for m in item["messages"] if m["role"] == "user")
        news_text = extract_news_text(user)
        label = int(item["label"])
        try:
            output = assistant.verify(news_text=news_text, images=item.get("images") or [], question=FORMAT_HINT_QUESTION if args.format_hint else None)
        except Exception:  # noqa: BLE001
            n_err += 1
            output = ""
            traceback.print_exc()
        pred = parse_verdict(output)
        y_true.append(label)
        y_pred.append(pred)

        score = None
        if output:
            try:
                score = judge_reasoning(
                    news_text, output, backend=judge_backend, model=judge_model,
                    images=item.get("images") or [], reference_label=label,
                )
                if score.get("overall") is not None:
                    judge_scores.append(float(score["overall"]))
            except Exception as e:  # noqa: BLE001
                print(f"[judge-error] {item.get('id')}: {e}")
        predictions.append(
            {"id": item.get("id"), "label": label, "pred": pred,
             "confidence": parse_confidence(output), "output": output, "judge": score}
        )
        print(f"[{i}/{len(items)}] id={item.get('id')} label={label} pred={pred}")
        if i % 5 == 0:  # 增量保存，中途中断也能保留已生成的输出
            part = ROOT / "outputs" / "eval" / args.tag
            part.mkdir(parents=True, exist_ok=True)
            (part / "predictions.partial.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions), encoding="utf-8"
            )

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics.update(
        {
            "judge_backend": judge_backend,
            "judge_model": judge_model if judge_backend == "openai" else None,
            "judge_overall_mean": round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else None,
            "judge_n": len(judge_scores),
            "generation_errors": n_err,
            "mode": mode,
            "model": assistant.model_name_or_path if mode == "vlm" else None,
            "lora": assistant.lora_path,
            "test_jsonl": str(test_path.relative_to(ROOT)) if test_path.is_relative_to(ROOT) else str(test_path),
        }
    )
    if mode == "mock":
        metrics["WARNING"] = "mock 模式为启发式占位，指标不可用于报告"
    if judge_backend == "rule":
        metrics["JUDGE_WARNING"] = "rule judge 只检查格式，不代表推理质量；请用 --judge openai"

    out_dir = ROOT / "outputs" / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[saved] {out_dir}")


if __name__ == "__main__":
    main()
