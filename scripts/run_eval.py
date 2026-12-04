"""在测试集上评估：检测 F1 + LLM-as-Judge 推理质量。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.llm_judge import judge_reasoning
from src.eval.metrics import compute_classification_metrics, parse_verdict
from src.inference.assistant import FakeNewsVerificationAssistant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "eval.yaml"))
    parser.add_argument("--limit", type=int, default=20, help="最多评估样本数（初始仓库默认小规模）")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    test_path = Path(cfg["data"]["test_jsonl"])
    if not test_path.exists():
        raise FileNotFoundError(f"缺少 {test_path}，请先运行 scripts/prepare_instruct_data.py")

    items = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
            if args.limit and len(items) >= args.limit:
                break

    asst_cfg = cfg["assistant"]
    assistant = FakeNewsVerificationAssistant(
        mode=asst_cfg.get("mode", "mock"),
        model_name_or_path=asst_cfg.get("model_name_or_path", "Qwen/Qwen2.5-VL-7B-Instruct"),
        lora_path=asst_cfg.get("lora_path"),
        load_4bit=asst_cfg.get("load_4bit", True),
        max_new_tokens=asst_cfg.get("max_new_tokens", 512),
    )

    y_true, y_pred = [], []
    judge_scores = []
    predictions = []

    for item in items:
        news = ""
        for m in item["messages"]:
            if m["role"] == "user":
                news = m["content"]
                break
        # 从 user prompt 中粗提取新闻正文
        if "【新闻文本】" in news:
            news_text = news.split("【新闻文本】", 1)[1]
            news_text = news_text.split("请结合配图", 1)[0].strip()
        else:
            news_text = news

        images = item.get("images") or []
        resolved_images = []
        for p in images:
            path = Path(p)
            if not path.is_file():
                path = ROOT / p
            resolved_images.append(path)
        output = assistant.verify(news_text=news_text, images=resolved_images)
        pred = parse_verdict(output)
        label = int(item.get("label"))

        if pred in (0, 1):
            y_true.append(label)
            y_pred.append(pred)

        jcfg = cfg.get("judge", {})
        score = judge_reasoning(
            news_text,
            output,
            backend=jcfg.get("backend", "rule"),
            model=jcfg.get("model", "gpt-4o"),
        )
        judge_scores.append(score["overall"])
        predictions.append(
            {
                "id": item.get("id"),
                "label": label,
                "pred": pred,
                "output": output,
                "judge": score,
            }
        )

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["judge_overall_mean"] = (
        round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else 0.0
    )
    metrics["num_evaluated"] = len(predictions)

    out_pred = Path(cfg["output"]["predictions_path"])
    out_met = Path(cfg["output"]["metrics_path"])
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    out_met.parent.mkdir(parents=True, exist_ok=True)

    with out_pred.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    out_met.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
