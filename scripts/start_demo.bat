@echo off
setlocal
cd /d %~dp0\..

if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=python"
)

if not exist "data\instruct\train.jsonl" (
  echo [info] preparing instruct data...
  %PY% scripts\prepare_instruct_data.py
)

echo [info] launching Gradio demo (mock mode by default)...
%PY% app\gradio_demo.py --mode mock --host 127.0.0.1 --port 8787

endlocal
