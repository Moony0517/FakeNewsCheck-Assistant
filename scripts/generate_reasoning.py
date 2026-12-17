"""
用强 VLM（教师）为训练样本生成真正“看过图”的结构化推理链（TRUST-Instruct 风格的蒸馏）。

任意 OpenAI 兼容接口均可：
  # OpenAI GPT-4o
  set OPENAI_API_KEY=sk-...
  python scripts/generate_reasoning.py --model gpt-4o

  # 阿里云百炼 DashScope（Qwen2.5-VL-72B 等）
  set OPENAI_API_KEY=sk-...
  set OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  python scripts/generate_reasoning.py --model qwen2.5-vl-72b-instruct

产出 data/teacher/answers.jsonl，再执行：
  python scripts/prepare_instruct_data.py --answers data/teacher/answers.jsonl --teacher-only

质量控制：
  - 给教师提供真实性标签作为“内部参考”，要求其基于图像与文本写出支持该结论的证据（标签条件化合理化）；
  - 教师结论与标签不一致、缺少必需小节、或泄露“参考标签”字样的回答会被拒绝并记入 rejected.jsonl；
  - 局限：教师仍可能对图像细节产生幻觉，建议人工抽检 50 条并在报告中给出通过率。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import parse_verdict
from src.train.data import read_jsonl
from src.utils.images import load_image
from src.utils.prompts import SECTION_KEYS, SYSTEM_PROMPT

LABEL_TEXT = {0: "真实", 1: "虚假"}
LEAK_WORDS = ("参考标签", "内部参考", "已知标签", "标签为", "根据标签")

HINT = (
    "\n\n【内部参考（严禁在回答中提及“参考/标签/已知”等字样）】\n"
    "该新闻图文经权威渠道核查，真实性为：{verdict}。\n"
    "请你像独立核查员一样，只依据你在图片中真实观察到的内容与文本本身，写出支持该结论的具体证据"
    "（如人物/场景/文字/时间线索、图文是否对应、措辞与来源问题）。\n"
    "不要编造图中看不到的细节；如果图像信息不足以支撑该结论，请在“可疑信号/置信度”中如实说明不确定性，"
    "并把“推理结论”写为“存疑”。"
)


def encode_image(path: str, max_side: int = 1024) -> str:
    img = load_image(path)
    w, h = img.size
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        img = img.resize((int(w * s), int(h * s)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_teacher_messages(item: Dict, image_encoder: Callable[[str], str] = encode_image) -> List[Dict]:
    user = next(m["content"] for m in item["messages"] if m["role"] == "user")
    verdict = LABEL_TEXT[int(item["label"])]
    content = [
        {"type": "image_url", "image_url": {"url": image_encoder(p)}} for p in item.get("images", [])
    ]
    content.append({"type": "text", "text": user + HINT.format(verdict=verdict)})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def validate_answer(answer: str, label: int) -> Tuple[bool, str]:
    if not answer or not answer.strip():
        return False, "empty"
    if any(w in answer for w in LEAK_WORDS):
        return False, "leaks_hint"
    missing = [k for k in SECTION_KEYS if k not in answer]
    if missing:
        return False, f"missing_sections:{','.join(missing)}"
    v = parse_verdict(answer)
    if v is None:
        return False, "no_verdict"
    if v == -1:
        return False, "teacher_uncertain"
    if v != int(label):
        return False, "verdict_mismatch"
    return True, "ok"


def call_teacher(client, model: str, messages: List[Dict], retries: int = 3, **kw) -> str:
    last: Optional[Exception] = None
    for i in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=messages, temperature=0.3, max_tokens=700, **kw
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"教师调用失败: {last}")


def main():
    p = argparse.ArgumentParser(description="教师模型蒸馏推理链")
    p.add_argument("--inputs", nargs="+", default=["data/instruct/train.jsonl", "data/instruct/val.jsonl"])
    p.add_argument("--out", default="data/teacher/answers.jsonl")
    p.add_argument("--rejected", default="data/teacher/rejected.jsonl")
    p.add_argument("--model", default=os.getenv("TEACHER_MODEL", "gpt-4o"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="只打印第一条请求的文本部分，不调用 API")
    args = p.parse_args()

    items: List[Dict] = []
    for path in args.inputs:
        items.extend(read_jsonl(ROOT / path))
    if args.limit:
        items = items[: args.limit]

    out_path, rej_path = ROOT / args.out, ROOT / args.rejected
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.is_file() else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"[teacher] model={args.model} total={len(items)} done={len(done)} todo={len(todo)}")

    if args.dry_run:
        if todo:
            msgs = build_teacher_messages(todo[0], image_encoder=lambda p: f"<image:{p}>")
            print(json.dumps(msgs, ensure_ascii=False, indent=2))
        return

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("请先设置环境变量 OPENAI_API_KEY（以及可选的 OPENAI_BASE_URL）")
    from openai import OpenAI

    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)

    def work(it: Dict):
        ans = call_teacher(client, args.model, build_teacher_messages(it))
        ok, why = validate_answer(ans, it["label"])
        return it, ans, ok, why

    n_ok = n_bad = 0
    with out_path.open("a", encoding="utf-8") as fo, rej_path.open("a", encoding="utf-8") as fr:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, it) for it in todo]
            for fut in as_completed(futs):
                try:
                    it, ans, ok, why = fut.result()
                except Exception as e:  # noqa: BLE001
                    print("[error]", e)
                    continue
                row = {"id": it["id"], "label": it["label"], "teacher": args.model, "answer": ans}
                if ok:
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
                    n_ok += 1
                else:
                    row["reject_reason"] = why
                    fr.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fr.flush()
                    n_bad += 1
                if (n_ok + n_bad) % 10 == 0:
                    print(f"[teacher] accepted={n_ok} rejected={n_bad}")
    total = n_ok + n_bad
    print(f"[done] accepted={n_ok} rejected={n_bad} pass_rate={n_ok / max(1, total):.1%}")


if __name__ == "__main__":
    main()
