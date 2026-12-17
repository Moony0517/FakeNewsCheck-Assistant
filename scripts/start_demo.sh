#!/usr/bin/env bash
# 一键启动 Demo（默认 mock）。额外参数会透传，例如：
#   bash scripts/start_demo.sh --mode vlm --lora outputs/qwen25vl-qlora-r16/lora_adapter
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -x .venv/bin/python ]]; then
  echo "[setup] creating virtual environment..."
  python3 -m venv .venv
fi
PY=.venv/bin/python

if ! "$PY" -c "import gradio, PIL, yaml" 2>/dev/null; then
  echo "[setup] installing demo requirements..."
  "$PY" -m pip install -q -U pip
  "$PY" -m pip install -r requirements.txt
fi

if [[ ! -f data/instruct/test.jsonl ]]; then
  echo "[setup] preparing instruct data..."
  "$PY" scripts/prepare_instruct_data.py
fi

echo "[run] launching demo, default URL http://127.0.0.1:8787"
exec "$PY" app/gradio_demo.py "$@"