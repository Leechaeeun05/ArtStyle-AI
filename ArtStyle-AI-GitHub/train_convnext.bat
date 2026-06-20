@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo  WikiArt ConvNeXt-Base 학습 시작
echo ========================================

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv가 없습니다.
    exit /b 1
)

if not exist "D:\dl_project_data\wikiart\classes.csv" (
    echo [ERROR] D:\dl_project_data\wikiart\classes.csv 가 없습니다.
    exit /b 1
)

venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1

echo.
echo ConvNeXt-Base 파인튜닝 시작...
venv\Scripts\python.exe training\finetune_convnext_wikiart.py --config training/config_convnext_base.yaml
if errorlevel 1 (
    echo [ERROR] 학습 실패
    exit /b 1
)

echo.
echo ========================================
echo  학습 완료!
echo  모델: models\convnext_base_wikiart_style\best_model.pt
echo.
echo  웹에서 사용하려면 .env 에 추가:
echo  MODEL_CHECKPOINT=models/convnext_base_wikiart_style/best_model.pt
echo  LABEL_MAP=models/convnext_base_wikiart_style/label_map.json
echo ========================================
pause
