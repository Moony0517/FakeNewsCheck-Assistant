"""
消融实验：LoRA 秩 {8,16,32} × 是否更新投影层，逐个训练 + 评估，并汇总成 Markdown 表。

  python scripts/run_ablation.py --dry-run                 # 只打印将执行的命令
  python scripts/run_ablation.py --judge openai            # 完整跑（需要 GPU 与 API Key）
  python scripts/run_ablation.py --summarize-only          # 只汇总 outputs/eval/*/metrics.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, dry):
    print("$", " ".join(cmd))
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def summarize() -> str:
    rows = []
    for mp in sorted((ROOT / "outputs" / "eval").glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows.append((mp.parent.name, m))
    head = "| 实验 | N | 覆盖率 | Acc | F1(虚假) | Macro-F1 | Judge | Judge后端 |\n|---|---|---|---|---|---|---|---|\n"
    body = ""
    for tag, m in rows:
        j = m.get("judge_overall_mean")
        body += (
            f"| {tag} | {m['n']} | {m['coverage']:.2f} | {m['accuracy']:.3f} | {m['f1']:.3f} | "
            f"{m['macro_f1']:.3f} | {'-' if j is None else f'{j:.2f}'} | {m.get('judge_backend')} |\n"
        )
    table = head + body
    out = ROOT / "outputs" / "eval" / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table, encoding="utf-8")
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--projector", choices=["off", "on", "both"], default="both")
    p.add_argument("--judge", default="openai", choices=["rule", "openai"])
    p.add_argument("--config", default="configs/train_qlora.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args()

    if not args.summarize_only:
        py = sys.executable
        variants = {"off": [False], "on": [True], "both": [False, True]}[args.projector]
        for r in args.ranks:
            for proj in variants:
                tag = f"r{r}" + ("_proj" if proj else "")
                out = f"outputs/ablation/{tag}"
                if not args.skip_train:
                    cmd = [py, "-m", "src.train.train_qlora", "--config", args.config,
                           "--lora-r", str(r), "--output-dir", out]
                    if proj:
                        cmd.append("--train-projector")
                    run(cmd, args.dry_run)
                run([py, "scripts/run_eval.py", "--mode", "vlm", "--lora", f"{out}/lora_adapter",
                     "--tag", tag, "--judge", args.judge], args.dry_run)
    if not args.dry_run:
        print(summarize())


if __name__ == "__main__":
    main()
