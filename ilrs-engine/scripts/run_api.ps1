# Start the Flask REST API on http://127.0.0.1:5000
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location "$root/backend"
try { & "$root/backend/.venv/Scripts/python.exe" -m ilrs.app }
finally { Pop-Location }
