@echo off
REM Double-click or run from cmd.exe: unit tests.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" test
pause
