@echo off
REM Double-click or run from cmd.exe: end-to-end smoke test on SYNTHETIC logits (no internet).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" smoke
pause
