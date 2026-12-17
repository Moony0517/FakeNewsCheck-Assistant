#!/usr/bin/env bash
# 云 GPU 一键冒烟：装依赖 -> 单测 -> dry-run -> 小规模 QLoRA 训练 -> 重载适配器推理。
# 用法（在仓库根目录）：
#   国内网络(AutoDL 等):  HF_MIRROR=1 bash scripts/cloud_smoke.sh
#   海外网络(Kaggle 等):  bash scripts/cloud_smoke.sh
# 可选环境变量：MODEL(默认 3B)  SAMPLES(默认 8)  EPOCHS(默认 1)  MAX_PIXELS(默认 301056)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
SAMPLES="${SAMPLES:-8}"
EPOCHS="${EPOCHS:-1}"
MAX_PIXELS="${MAX_PIXELS:-301056}"
OUT="${OUT:-outputs/adapter_smoke}"

if [[ "${HF_MIRROR:-0}" == "1" ]]; then
  export HF_ENDPOINT=https://hf-mirror.com
fi
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "===== [1/5] GPU 检查 ====="
nvidia-smi -L
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA 不可用：请确认已开机带卡实例，且 torch 是 CUDA 版"
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0),
      "| capability:", torch.cuda.get_device_capability())
PY

echo "===== [2/5] 安装依赖 ====="
pip install -q -r requirements-vlm.txt
python - <<'PY'
import torch
assert torch.cuda.is_available(), "pip 把 torch 换成了 CPU 版！请到 pytorch.org 按 CUDA 版本重装 torch/torchvision"
PY

echo "===== [3/5] 单元测试 + dry-run ====="
python -m pytest -q
python -m src.train.train_qlora --dry-run --model "$MODEL" --max-samples 4 | tail -n 12

echo "===== [4/5] QLoRA 冒烟训练 (model=$MODEL samples=$SAMPLES epochs=$EPOCHS) ====="
python -m src.train.train_qlora \
  --model "$MODEL" --max-samples "$SAMPLES" --num-epochs "$EPOCHS" \
  --lora-r 16 --max-pixels "$MAX_PIXELS" --output-dir "$OUT"

echo "===== [5/5] 重载适配器并推理 ====="
MODEL="$MODEL" OUT="$OUT" MAX_PIXELS="$MAX_PIXELS" python - <<'PY'
import json, os
from src.inference.assistant import FakeNewsVerificationAssistant

item = next(json.loads(l) for l in open("data/instruct/test.jsonl", encoding="utf-8"))
asst = FakeNewsVerificationAssistant(
    mode="vlm", model_name_or_path=os.environ["MODEL"],
    lora_path=os.environ["OUT"] + "/lora_adapter",
    max_new_tokens=200, max_pixels=int(os.environ["MAX_PIXELS"]),
)
out = asst.verify("某地发生地震，伤亡情况不明。", images=item["images"])
print("----- 模型输出 -----")
print(out)
assert out.strip(), "输出为空"
print("\nCLOUD SMOKE PASSED")
PY
