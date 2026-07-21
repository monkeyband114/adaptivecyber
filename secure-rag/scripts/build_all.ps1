# secure-rag build pipeline: data -> classifier -> index -> tests -> evaluation.
# Mirrors ilrs-engine/scripts/build_all.ps1. Run from secure-rag/.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
Set-Location $root
$py = ".\.venv\Scripts\python.exe"

Write-Host "==> 1/5 Build datasets (prompts + synthetic docs)" -ForegroundColor Cyan
& $py -m data.build_dataset

Write-Host "==> 2/5 Train the leakage-risk classifier" -ForegroundColor Cyan
& $py -m middleware.train

Write-Host "==> 3/5 Build the FAISS index (downloads embedder on first run)" -ForegroundColor Cyan
& $py -m rag.ingest

Write-Host "==> 4/5 Run tests" -ForegroundColor Cyan
& $py -m pytest

Write-Host "==> 5/5 Evaluate (metrics + figures + tuned tau)" -ForegroundColor Cyan
& $py -m evaluation.evaluate

Write-Host "Build complete. See evaluation/results.json." -ForegroundColor Green
