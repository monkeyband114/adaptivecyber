# Run the secure-rag React UI on http://localhost:5174 (proxies /api to 5001)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
Set-Location (Join-Path $root "frontend")
npm run dev
