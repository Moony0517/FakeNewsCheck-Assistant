#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
else
  PY=python
fi

if [[ ! -f data/instruct/train.jsonl ]]; then
  echo "[info] preparing instruct data..."
  "$PY" scripts/prepare_instruct_data.py
fi

echo "[info] launching Gradio demo (mock mode by default)..."
"$PY" app/gradio_demo.py --mode mock --host 127.0.0.1 --port 8787
