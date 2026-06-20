$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "WikiArt Best Accuracy Training"
& .\venv\Scripts\python.exe scripts\verify_data.py
& .\venv\Scripts\python.exe training\train_best.py --config training/config_best.yaml
