# secure-rag setup — venv + backend deps + frontend deps.
# Mirrors ilrs-engine/scripts/setup.ps1 conventions. Run from secure-rag/.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
Set-Location $root

Write-Host "==> Creating Python 3.11 venv" -ForegroundColor Cyan
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (Get-Command npm -ErrorAction SilentlyContinue) {
  Write-Host "==> Installing frontend deps" -ForegroundColor Cyan
  Push-Location frontend; npm install; Pop-Location
} else {
  Write-Host "npm not found — skipping frontend (optional)." -ForegroundColor Yellow
}
Write-Host "Setup complete." -ForegroundColor Green
