@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo  ConvNeXt-XL 384 (IN-22K) 학습 시작
echo ========================================

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv가 없습니다.
    exit /b 1
)

venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1

venv\Scripts\python.exe training\finetune_convnext_wikiart.py --config training/config_convnext_xl_384.yaml
if errorlevel 1 (
    echo [ERROR] 학습 실패
    exit /b 1
)

echo.
echo ========================================
echo  완료: models\convnext_xl_384_wikiart_style\best_model.pt
echo  .env 설정:
echo  MODEL_CHECKPOINT=models/convnext_xl_384_wikiart_style/best_model.pt
echo  LABEL_MAP=models/convnext_xl_384_wikiart_style/label_map.json
echo ========================================
pause
