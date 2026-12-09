# Create the virtual environment and install the CPU requirements (Windows PowerShell 5.1 or 7).
#
# HOW TO RUN (from anywhere):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1 -WithData     # also installs `datasets` (for P0.1 / P0.2)
#
# Needs Python 3.10+ on PATH (https://www.python.org/downloads/, tick "Add python.exe to PATH").
# GPU libraries (torch, transformers) are NOT installed: training runs on Kaggle (see kaggle_code\).
param([switch]$WithData)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed. Is Python installed and on PATH?" }
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install -r requirements.txt
if ($WithData) { & $Py -m pip install -r requirements-data.txt }
& $Py -c "import numpy, scipy, sklearn, yaml, matplotlib; print('OK: numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__)"
Write-Host ""
Write-Host "Done. Next:  powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 test"
