# Run the secure-rag Flask API on http://127.0.0.1:5001
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
Set-Location $root
.\.venv\Scripts\python.exe -m api.app
