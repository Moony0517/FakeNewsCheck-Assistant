"""抽查教师蒸馏答案：随机抽样 -> 生成 HTML（图片 + 新闻文本 + 教师回答 + 判定按钮）。

用法：
  python scripts/spot_check.py --n 24 --seed 0
  然后用浏览器打开 outputs/spot_check/index.html。
  每条下面选「相符 / 幻觉 / 其他问题」，页面顶部会实时统计；
  点「导出 CSV」把结果保存下来（下载到浏览器默认目录），发给我或放进报告。
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.images import load_image  # noqa: E402


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def img_data_uri(path: Path, max_side: int = 900) -> str:
    img = load_image(str(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>教师答案抽查</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1100px;margin:0 auto;padding:12px;background:#f5f6f8}
#bar{position:sticky;top:0;background:#222;color:#fff;padding:10px 14px;border-radius:8px;z-index:9;display:flex;gap:16px;align-items:center}
.card{background:#fff;border-radius:10px;padding:14px;margin:14px 0;display:grid;grid-template-columns:340px 1fr;gap:16px;box-shadow:0 1px 4px #0002}
.card img{max-width:100%;border-radius:6px}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;color:#fff}
.t0{background:#2a8f4e}.t1{background:#c0392b}
pre{white-space:pre-wrap;font-family:inherit;margin:6px 0}
.news{max-height:130px;overflow:auto;background:#fafafa;padding:6px;border:1px solid #eee;font-size:13px;color:#444}
.ans{background:#eef5ff;padding:8px;border-radius:6px;font-size:14px}
label{margin-right:14px;cursor:pointer}
</style>
<div id="bar"><b>抽查进度</b><span id="stat"></span><button onclick="exportCsv()">导出 CSV</button></div>
%CARDS%
<script>
const ids=%IDS%;
function stat(){let c={ok:0,hall:0,other:0,none:0};
 ids.forEach((id,i)=>{const v=document.querySelector('input[name=r'+i+']:checked');c[v?v.value:'none']++});
 document.getElementById('stat').textContent=`相符 ${c.ok} ｜ 幻觉 ${c.hall} ｜ 其他问题 ${c.other} ｜ 未判 ${c.none}`;}
document.addEventListener('change',stat);stat();
function exportCsv(){let rows=['id,label,judgement'];
 ids.forEach((id,i)=>{const v=document.querySelector('input[name=r'+i+']:checked');rows.push(id.id+','+id.label+','+(v?v.value:''))});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+rows.join('\\n')],{type:'text/csv'}));
 a.download='spot_check_result.csv';a.click();}
</script></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="data/teacher/answers.jsonl")
    ap.add_argument("--train", default="data/instruct/train.jsonl")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/spot_check/index.html")
    args = ap.parse_args()

    answers = {a["id"]: a for a in read_jsonl(ROOT / args.answers)}
    items = {r["id"]: r for r in read_jsonl(ROOT / args.train)}
    pool = [i for i in answers if i in items]
    # 虚假、真实各抽一半，保证虚假样本被充分检查
    fake = [i for i in pool if int(answers[i]["label"]) == 1]
    real = [i for i in pool if int(answers[i]["label"]) == 0]
    rng = random.Random(args.seed)
    rng.shuffle(fake)
    rng.shuffle(real)
    half = args.n // 2
    chosen = fake[:half] + real[: args.n - half]
    rng.shuffle(chosen)

    cards, metas = [], []
    for k, sid in enumerate(chosen):
        r, a = items[sid], answers[sid]
        label = int(a["label"])
        text_path = ROOT / r["meta"]["text_path"]
        news = text_path.read_text(encoding="utf-8", errors="ignore") if text_path.exists() else ""
        imgs = "".join(f'<img src="{img_data_uri(ROOT / p)}">' for p in r["images"][:2])
        cards.append(
            f'<div class="card"><div>{imgs}</div><div>'
            f'<span class="tag t{label}">标签：{"虚假" if label else "真实"}</span> <small>{html.escape(sid)}</small>'
            f'<div class="news"><pre>{html.escape(news[:1200])}</pre></div>'
            f'<div class="ans"><pre>{html.escape(a["answer"])}</pre></div>'
            f'<p><label><input type="radio" name="r{k}" value="ok">相符</label>'
            f'<label><input type="radio" name="r{k}" value="hall">幻觉(描述了图里没有的)</label>'
            f'<label><input type="radio" name="r{k}" value="other">其他问题</label></p>'
            f"</div></div>"
        )
        metas.append({"id": sid, "label": label})

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        PAGE.replace("%CARDS%", "\n".join(cards)).replace("%IDS%", json.dumps(metas, ensure_ascii=False)),
        encoding="utf-8",
    )
    print(f"[spot_check] 已生成 {out}（{len(chosen)} 条：虚假 {min(half, len(fake))}）")


if __name__ == "__main__":
    main()
