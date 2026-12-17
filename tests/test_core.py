"""核心逻辑冒烟测试（CPU、无需下载模型）。运行：pytest -q"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from src.data.convert_instruct import convert_all_splits
from src.eval.metrics import (
    compute_classification_metrics,
    parse_confidence,
    parse_verdict,
    relaxed_accuracy,
)
from src.inference.assistant import FakeNewsVerificationAssistant
from src.train.data import IGNORE_INDEX, mask_prompt_labels, truncate_user_prompt
from src.utils.prompts import build_user_prompt, extract_news_text
from src.utils.video import sample_video_frames, uniform_indices

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------- 指标 ---------------------------------- #
def test_parse_verdict_takes_last_and_ignores_noise():
    assert parse_verdict("4. 推理结论：虚假\n5. 置信度：70") == 1
    assert parse_verdict("推理结论: **真实**") == 0
    assert parse_verdict("推理结论：存疑") == -1
    # 正文里出现“真”字/“fake”不应被误判
    assert parse_verdict("这是真的吗？fake news? 无结论") is None
    assert parse_verdict("推理结论：真实 ... 修正后 推理结论：虚假") == 1
    assert parse_confidence("5. 置信度：72。依据…") == 72


def test_parse_markdown_style_outputs():
    # 教师 / 基座模型的真实输出风格：加粗标题、换行后列表项、小标题、开场白
    a = "1. **图像观察**：\n   - x\n\n   4. **推理结论**：\n      - **真实**。\n   5. **置信度**：\n      - **98**。"
    assert parse_verdict(a) == 0 and parse_confidence(a) == 98
    b = "基于您提供的图片，以下是核查：\n### 1. 图像观察\n...\n4. 推理结论：**存疑**\n5. 置信度：60"
    assert parse_verdict(b) == -1
    c = "#### 4. 推理结论\n虚假\n#### 5. 置信度\n80%"
    assert parse_verdict(c) == 1
    assert parse_verdict("4. 推理结论：综合来看内容可信") is None


def test_clean_markdown_strips_preamble_and_bold():
    from src.utils.prompts import clean_markdown

    out = clean_markdown("好的，如下：\n### 1. 图像观察\n  **x**\n2. 图文一致性：y")
    assert out.startswith("1. 图像观察") and "**" not in out and "\n  " not in out


def test_unparsed_and_uncertain_count_as_wrong():
    m = compute_classification_metrics([0, 1, 1, 0], [0, 1, None, -1])
    assert m["coverage"] == 0.5
    assert m["accuracy"] == 0.5  # 后两个被当作答错，而不是被丢弃
    assert compute_classification_metrics([1, 0], [1, 0])["f1"] == 1.0


def test_relaxed_accuracy():
    assert relaxed_accuracy("100", ["103"])
    assert not relaxed_accuracy("100", ["110"])
    assert relaxed_accuracy("12%", ["12"])
    assert relaxed_accuracy("Yes.", ["yes"])
    assert not relaxed_accuracy("no", ["yes"])


# ---------------------------- 提示词/截断 ---------------------------- #
def test_extract_and_truncate_roundtrip():
    news = "某地发生地震。" * 300
    user = build_user_prompt(news, question="可信吗？", note="其中最后 3 张为视频抽帧。")
    assert extract_news_text(user).startswith("某地发生地震")
    short = truncate_user_prompt(user, 100)
    assert "【核查问题】" in short and "请结合配图" in short
    assert len(short) < len(user)


def test_mask_prompt_labels():
    labels = mask_prompt_labels([5, 6, 7, 8], prompt_len=2)
    assert labels == [IGNORE_INDEX, IGNORE_INDEX, 7, 8]


# ---------------------------- 视频 ----------------------------------- #
def test_uniform_indices():
    assert uniform_indices(100, 4) == [12, 37, 62, 87]
    assert uniform_indices(3, 8) == [0, 1, 2]


def test_video_sampling(tmp_path):
    imageio = pytest.importorskip("imageio")
    pytest.importorskip("imageio_ffmpeg")
    import numpy as np

    p = tmp_path / "v.mp4"
    with imageio.get_writer(str(p), fps=10) as w:
        for i in range(30):
            w.append_data(np.full((64, 96, 3), i * 8, dtype=np.uint8))
    frames = sample_video_frames(p, num_frames=4)
    assert len(frames) == 4 and frames[0].size == (96, 64)
    # 亮度应随时间单调递增
    means = [sum(f.convert("L").getdata()) / (96 * 64) for f in frames]
    assert means == sorted(means)


# ---------------------------- mock 助手 ------------------------------ #
@pytest.fixture(scope="module")
def mock_assistant():
    return FakeNewsVerificationAssistant(mode="mock")


def _noise(seed: int, size=(80, 80)) -> Image.Image:
    import random

    r = random.Random(seed)
    img = Image.new("RGB", size)
    img.putdata([(r.randrange(256),) * 3 for _ in range(size[0] * size[1])])
    return img


def test_mock_verify_structure(mock_assistant):
    out = mock_assistant.verify("震惊！内部消息称某地将永久封城，不转不是中国人", images=[_noise(1)])
    assert parse_verdict(out) == 1
    for key in ("图像观察", "图文一致性", "可疑信号", "推理结论", "置信度", "mock"):
        assert key in out


def _structured(kind: str, size=(96, 96)) -> Image.Image:
    img = Image.new("L", size)
    w, h = size
    if kind == "grad":  # 左亮右暗 + 一个亮块
        px = [255 - int(255 * x / w) for y in range(h) for x in range(w)]
    else:  # 棋盘
        px = [255 if ((x // 12) + (y // 12)) % 2 else 0 for y in range(h) for x in range(w)]
    img.putdata(px)
    return img.convert("RGB")


def test_mock_compare_uses_image_hash(mock_assistant):
    a = _structured("grad")
    same = mock_assistant.compare([a, a.resize((120, 120))])
    diff = mock_assistant.compare([a, _structured("checker")])
    assert "推理结论：一致" in same
    assert "推理结论：不一致" in diff
    with pytest.raises(ValueError):
        mock_assistant.compare([a])


def test_mock_followup_notice(mock_assistant):
    conv = mock_assistant.prepare_verify("某新闻文本，足够长的一段", images=[_noise(3)])
    conv = conv.add_assistant("ans").add_user("再解释一下")
    assert "不支持追问" in mock_assistant.run(conv)


# ---------------------------- 数据清洗 ------------------------------- #
def _make_sample(root: Path, split: str, label: int, name: str, text: str, seed: int):
    d = root / split / str(label) / name
    d.mkdir(parents=True)
    (d / "text.txt").write_text(text, encoding="utf-8")
    _noise(seed, (64, 64)).save(d / "image.jpg")


def test_convert_dedup_leak_and_resplit(tmp_path):
    raw = tmp_path / "raw"
    for i in range(10):
        _make_sample(raw, "train", i % 2, f"s{i}", f"训练样本文本编号 {i} 号内容足够长", i)
    _make_sample(raw, "test", 0, "t0", "测试样本一，内容足够长的文字", 100)
    _make_sample(raw, "test", 1, "t1", "太短", 101)  # 太短 -> 丢弃
    _make_sample(raw, "val", 0, "v0", "测试样本一，内容足够长的文字", 102)  # 与 test 重复 -> 泄漏丢弃
    _make_sample(raw, "train", 1, "dup", "训练样本文本编号 3 号内容足够长", 103)  # 重复

    out = tmp_path / "out"
    stats = convert_all_splits(raw, out, min_val=3, val_ratio=0.3)
    assert stats["test"]["kept"] == 1 and stats["test"]["dropped"]["text_too_short"] == 1
    assert stats["val"]["dropped"]["leak_from_other_split"] == 1
    assert stats["train"]["dropped"]["duplicate_in_split"] == 1
    assert stats["val"]["kept"] >= 2 and stats["train"]["kept"] + stats["val"]["kept"] == 10

    ids = {s: {json.loads(l)["id"] for l in (out / f"{s}.jsonl").open(encoding="utf-8")} for s in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"])


def test_convert_with_teacher_answers(tmp_path):
    raw = tmp_path / "raw"
    _make_sample(raw, "train", 1, "a", "这是一条足够长的待核查新闻文本内容", 1)
    ans = tmp_path / "ans.jsonl"
    ans.write_text(json.dumps({"id": "train/1/a", "answer": "…推理结论：虚假…", "teacher": "gpt-4o"}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    convert_all_splits(raw, out, splits=["train"], answers_path=ans, teacher_only=True)
    row = json.loads((out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["meta"]["answer_source"] == "teacher:gpt-4o"
    assert row["messages"][-1]["content"].startswith("…推理结论")


# ---------------------------- 教师蒸馏校验 ---------------------------- #
def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GOOD = "1. 图像观察：a\n2. 图文一致性：b\n3. 可疑信号：c\n4. 推理结论：虚假\n5. 置信度：80。d"


def test_teacher_validation():
    g = _load_script("generate_reasoning")
    assert g.validate_answer(GOOD, 1) == (True, "ok")
    assert g.validate_answer(GOOD, 0)[1] == "verdict_mismatch"
    assert g.validate_answer(GOOD.replace("置信度", "x"), 1)[1].startswith("missing_sections")
    assert g.validate_answer(GOOD + "（根据标签为虚假）", 1)[1] == "leaks_hint"
    assert g.validate_answer(GOOD.replace("虚假", "存疑"), 1)[1] == "teacher_uncertain"


# ---------------------------- collator -------------------------------- #
def test_collator_padding():
    torch = pytest.importorskip("torch")
    from src.train.data import SFTCollator

    mk = lambda n: {
        "input_ids": torch.arange(n), "attention_mask": torch.ones(n, dtype=torch.long),
        "labels": torch.arange(n), "pixel_values": torch.zeros(4, 8),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }
    b = SFTCollator(pad_token_id=0)([mk(3), mk(5)])
    assert b["input_ids"].shape == (2, 5)
    assert b["labels"][0, -1].item() == IGNORE_INDEX and b["attention_mask"][0, -1].item() == 0
    assert b["pixel_values"].shape == (8, 8) and b["image_grid_thw"].shape == (2, 3)
