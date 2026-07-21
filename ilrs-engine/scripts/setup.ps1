# One-command setup: venv + backend deps + frontend deps.
# Usage:  ./scripts/setup.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

Write-Host '==> Creating Python virtual environment' -ForegroundColor Cyan
py -3.11 -m venv "$root/backend/.venv"

$py = "$root/backend/.venv/Scripts/python.exe"
Write-Host '==> Installing backend dependencies' -ForegroundColor Cyan
& $py -m pip install --upgrade pip -q
& $py -m pip install -r "$root/backend/requirements.txt" -q

Write-Host '==> Installing frontend dependencies' -ForegroundColor Cyan
Push-Location "$root/frontend"
npm install
Pop-Location

Write-Host ''
Write-Host 'Setup complete. Next:' -ForegroundColor Green
Write-Host '  ./scripts/build_all.ps1   # generate data, train, test, evaluate'
Write-Host '  ./scripts/run_api.ps1     # start the API   (port 5000)'
Write-Host '  ./scripts/run_ui.ps1      # start the UI    (port 5173)'
