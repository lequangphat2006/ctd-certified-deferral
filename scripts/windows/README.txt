Windows helpers
===============
setup_env.ps1 / .bat   create .venv and install requirements (once)
run.ps1                one entry point for every local task: test, smoke, verify, report, splits, audit, p01, p07, p07quick, p07c, p07b, freeze, phase2
run_tests.bat, run_smoke.bat   double-click versions

Typical session (PowerShell opened in the repo folder):
    powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1
    powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 test
    powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 smoke
    powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 audit
    powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 p07

Rules for Windows
  * Do not redirect with ">" in PowerShell 5 (UTF-16 output). Scripts write their own UTF-8 files into results\ ;
    for console text use:  ... | Tee-Object -FilePath logs\name.txt
  * Training (GPU) is NOT done on Windows; use kaggle_code\.
  * Paths in the docs use backslashes for Windows; the Python code accepts both.
