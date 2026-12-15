# One entry point for every local (CPU) task on Windows. Replaces the Makefile, which needs `make`.
#
# HOW TO RUN (from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 <task> [extra arguments for the python script]
# or, inside an already open PowerShell:   Set-ExecutionPolicy -Scope Process Bypass ; .\scripts\windows\run.ps1 <task>
#
# Tasks
#   help         show this list
#   test         unit tests (about 1 minute)
#   smoke        end-to-end smoke test on SYNTHETIC logits (no internet, about 1-2 minutes)
#   verify       recompute stored Phase 0 cells and compare bit-for-bit
#   report       rebuild the Phase 0 report and figure from results\phase0
#   splits       P0.2  build leak-free splits           (needs internet + `pip install datasets`)
#   audit        P0.2b audit the split files            (no internet)
#   p01          P0.1  data checks                      (needs internet + datasets)
#   p07          P0.7  feasibility on real logits, all seeds in logits\goemotions\deberta-v3-base
#   p07quick     P0.7  quick test (n-boot 100, no eps probe)
#   p07c         P0.7c eps_hat multiplier calibration (input of A-012; no Eval-pool)
#   p09/p09a     EXPLORATORY v3 (A-014): LS-PPI feasibility on GoEmotions / coverage simulation
#   p11          EXPLORATORY v3 (A-015): two-tier guarantees on GoEmotions (--logits-dir PATH)
#   p12          EXPLORATORY v4 (A-016 draft): PhishVN roles + partition audit (needs data\raw\phishvn)
#   p13          EXPLORATORY v4: PhishVN Tier S/E on DEV rows only (add --bronze for the source-shift stress)
#   p15          v4 (A-017): diagnostics - audit ablation, gold/silver, temporal control inside train+val (add --resume)
#   p13b         v4: dry-run of the PhishVN freeze (add --confirm to write it)
#   p14          v4: opens the PhishVN final rows ONCE (needs a pushed freeze; add --open-final)
#   p10,p10b-d   EXPLORATORY v3 (A-014): LoRA-rank bridge on UIT-VSFC logits (needs --peft PATH)
#   p07b         P0.7b pool-size sensitivity sweep
#   freeze       P0.8  dry-run of the freeze (add --confirm to write it)
#   phase2       Phase 2 baseline comparison on the Eval-pool (needs a valid freeze; add --open-eval-pool)
# Extra arguments are passed through, e.g.:   run.ps1 p07 --n-boot 200 --tvds 0.0 0.2
$ErrorActionPreference = "Stop"
$Task = "help"
if ($args.Count -gt 0) { $Task = [string]$args[0] }
$Rest = @()
if ($args.Count -gt 1) { $Rest = $args[1..($args.Count - 1)] }
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = Join-Path $Root "src"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

function Invoke-Py {
    param([string[]]$PyArgs)
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code $LASTEXITCODE" }
}

switch ($Task) {
    "test"     { Invoke-Py (@("-m", "unittest", "discover", "-s", "tests", "-v") + $Rest) }
    "smoke"    { Invoke-Py (@("scripts\p00_smoke_test.py") + $Rest) }
    "verify"   {
        Invoke-Py @("-m", "ctd.phase0", "verify", "--world", "K7", "--cell-index", "7", "--reps", "3", "--results-dir", "results\phase0", "--eps-method", "cluster")
        Invoke-Py @("-m", "ctd.phase0", "verify", "--world", "K77", "--cell-index", "3", "--reps", "2", "--results-dir", "results\phase0", "--eps-method", "cluster")
    }
    "report"   { $env:CTD_OUT = "results\phase0"; Invoke-Py @("-m", "ctd.phase0", "report") | Out-Null }
    "splits"   { Invoke-Py (@("scripts\p02_make_splits.py") + $Rest) }
    "audit"    { Invoke-Py (@("scripts\p02b_verify_splits.py") + $Rest) }
    "p01"      { Invoke-Py (@("scripts\p01_check_data.py", "--datasets", "goemotions", "banking77", "--out", "data\manifests\data_manifest.json") + $Rest) }
    "p07"      { Invoke-Py (@("scripts\p07_feasibility.py", "--logits-dir", "logits\goemotions\deberta-v3-base") + $Rest) }
    "p07quick" { Invoke-Py (@("scripts\p07_feasibility.py", "--logits-dir", "logits\goemotions\deberta-v3-base", "--n-boot", "100", "--no-probe") + $Rest) }
    "p07c"     { Invoke-Py (@("scripts\p07c_calibrate_eps.py") + $Rest) }
    "p07b"     { Invoke-Py (@("scripts\p07b_pool_sweep.py") + $Rest) }
    "p09"      { Invoke-Py (@("scripts\p09_lsppi_feasibility.py") + $Rest) }
    "p09a"     { Invoke-Py (@("scripts\p09a_lsppi_simulation.py") + $Rest) }
    "p11"      { Invoke-Py (@("scripts\p11_tiers_goemotions.py") + $Rest) }
    "p12"      { Invoke-Py (@("scripts\p12_phishvn_prepare.py") + $Rest) }
    "p13"      { Invoke-Py (@("scripts\p13_phishvn_tiers.py") + $Rest) }
    "p15"      { Invoke-Py (@("scripts\p15_phishvn_diagnostics.py") + $Rest) }
    "p13b"     { Invoke-Py (@("scripts\p13b_freeze_phishvn.py") + $Rest) }
    "p14"      { Invoke-Py (@("scripts\p14_phishvn_final.py") + $Rest) }
    "p10"      { Invoke-Py (@("scripts\p10_lora_rank_bridge.py") + $Rest) }
    "p10b"     { Invoke-Py (@("scripts\p10b_rank_equivalence.py") + $Rest) }
    "p10c"     { Invoke-Py (@("scripts\p10c_positive_control.py") + $Rest) }
    "p10d"     { Invoke-Py (@("scripts\p10d_vsfc_iw_vs_lsppi.py") + $Rest) }
    "freeze"   { Invoke-Py (@("scripts\p08_freeze.py") + $Rest) }
    "phase2"   { Invoke-Py (@("scripts\p2_baseline_comparison.py") + $Rest) }
    default {
        Get-Content $MyInvocation.MyCommand.Path | Select-Object -First 30 | ForEach-Object { $_ -replace '^# ?', '' }
    }
}
