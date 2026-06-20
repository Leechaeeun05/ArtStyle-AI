$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "========================================"
Write-Host " WikiArt ConvNeXt-Base 학습 시작"
Write-Host "========================================"

& .\venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"

Write-Host ""
Write-Host "ConvNeXt-Base 파인튜닝 시작..."
& .\venv\Scripts\python.exe training\finetune_convnext_wikiart.py --config training/config_convnext_base.yaml

Write-Host ""
Write-Host "완료: models/convnext_base_wikiart_style/best_model.pt"
