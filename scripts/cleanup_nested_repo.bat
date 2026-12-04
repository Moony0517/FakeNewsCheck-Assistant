@echo off
REM 若根目录仍残留空的 Multimodal-FakeNews-Assistant（被 IDE 占用删不掉），关闭 Cursor 对该文件夹的占用后运行本脚本。
cd /d %~dp0\..
if exist "Multimodal-FakeNews-Assistant" (
  rd /s /q "Multimodal-FakeNews-Assistant"
  if exist "Multimodal-FakeNews-Assistant" (
    echo [warn] 仍无法删除，请先关闭占用该目录的程序后重试。
  ) else (
    echo [ok] 已删除 Multimodal-FakeNews-Assistant
  )
) else (
  echo [ok] 目录不存在，无需清理
)
