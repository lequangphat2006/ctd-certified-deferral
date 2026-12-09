@echo off
REM Double-click or run from cmd.exe: create .venv and install requirements.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_env.ps1"
pause
