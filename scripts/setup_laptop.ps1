# Sets up the CPU-measurement environment on the Windows laptop (implementation Stage 1).
# Run from PowerShell:   powershell -ExecutionPolicy Bypass -File scripts\setup_laptop.ps1
# Optional:              -DataDir "H:\My Drive\Thesis\thesis_data\msmarco_passage\raw"
# Status: written 24 Nov 2026, NOT yet run on the laptop. Send back the console output and logs\env_laptop_*.json.
param([string]$DataDir = "H:\My Drive\Thesis\thesis_data\msmarco_passage\raw")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw "Python launcher 'py' not found. Install Python 3.12 or 3.13 from python.org (tick 'Add to PATH') and retry." }
py -V
if (-not (Test-Path .venv)) { py -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
# Pinned CPU build first (same version as training); fall back to the newest CPU build if that version is not offered.
& $py -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { Write-Warning "torch 2.14.1 CPU not available; installing the newest CPU build. Record this in docs/experiment_log.md."; & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu }
& $py -m pip install -r requirements.txt
& $py -m pip install -e .
New-Item -ItemType Directory -Force logs | Out-Null
$env:CUDA_VISIBLE_DEVICES = ""
& $py -m pytest -q
& $py scripts\check_env.py --role laptop --data-dir $DataDir
$stamp = Get-Date -Format "yyyyMMdd"
& $py -m pip freeze | Out-File -Encoding ascii "logs\pip_freeze_laptop_$stamp.txt"
Write-Host "`nDone. Before any timing run: plug in, Power mode = Best performance, close other programs (see docs\environment.md)."
