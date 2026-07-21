# Generate data -> train -> test -> evaluate, in order.
# Usage:  ./scripts/build_all.ps1 [-Rows 5000]
param([int]$Rows = 5000)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = "$root/backend/.venv/Scripts/python.exe"

Push-Location "$root/backend"
try {
    Write-Host '==> [1/4] Generating synthetic dataset' -ForegroundColor Cyan
    & $py -m ilrs.datagen --rows $Rows

    Write-Host '==> [2/4] Training model' -ForegroundColor Cyan
    & $py -m ilrs.train

    Write-Host '==> [3/4] Running unit tests' -ForegroundColor Cyan
    & $py -m pytest

    Write-Host '==> [4/4] Evaluating (5-fold CV)' -ForegroundColor Cyan
    & $py evaluate.py
}
finally { Pop-Location }

Write-Host ''
Write-Host 'Pipeline complete.' -ForegroundColor Green
