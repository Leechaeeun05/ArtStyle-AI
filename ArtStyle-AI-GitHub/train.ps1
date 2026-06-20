$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "========================================"
Write-Host " WikiArt ConvNeXt-Tiny 학습 시작"
Write-Host "========================================"

if (-not (Test-Path "venv\Scripts\python.exe")) {
    Write-Host "[ERROR] venv가 없습니다." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "D:\dl_project_data\wikiart\classes.csv")) {
    Write-Host "[ERROR] D:\dl_project_data\wikiart\classes.csv 가 없습니다." -ForegroundColor Red
    Write-Host "archive.zip 압축 해제가 완료될 때까지 기다려주세요."
    exit 1
}

Write-Host "[1/2] 데이터 검증..."
& .\venv\Scripts\python.exe scripts\verify_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
& .\venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "[2/2] 파인튜닝 시작..."
& .\venv\Scripts\python.exe training\finetune_convnext_wikiart.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] 학습 실패" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "========================================"
Write-Host " 학습 완료!"
Write-Host " 모델: models\convnext_tiny_wikiart_style\best_model.pt"
Write-Host " 웹 실행: .\run_server.ps1"
Write-Host "========================================"
