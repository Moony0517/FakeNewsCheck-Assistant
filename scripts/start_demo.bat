@echo off
REM 一键启动 Demo（默认 mock）。额外参数会透传，例如：
REM   scripts\start_demo.bat --mode vlm --lora outputs\qwen25vl-qlora-r16\lora_adapter
setlocal
cd /d %~dp0\..

if not exist ".venv\Scripts\python.exe" (
  echo [setup] creating virtual environment...
  python -m venv .venv || goto :err
)
set "PY=.venv\Scripts\python.exe"

%PY% -c "import gradio, PIL, yaml" 2>nul || (
  echo [setup] installing demo requirements...
  %PY% -m pip install -q -U pip
  %PY% -m pip install -r requirements.txt || goto :err
)

if not exist "data\instruct\test.jsonl" (
  echo [setup] preparing instruct data...
  %PY% scripts\prepare_instruct_data.py || goto :err
)

echo [run] launching demo, default URL http://127.0.0.1:8787
%PY% app\gradio_demo.py %*
goto :eof

:err
echo [error] setup failed.
exit /b 1