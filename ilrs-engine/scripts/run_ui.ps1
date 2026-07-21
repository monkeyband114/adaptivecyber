# Start the React (Vite) dev server on http://localhost:5173
# Requires the API to be running (scripts/run_api.ps1) — /api is proxied to it.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location "$root/frontend"
try { npm run dev }
finally { Pop-Location }
