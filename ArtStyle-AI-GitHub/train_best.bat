@echo off
setlocal
cd /d "%~dp0"

rem GPU 메모리 단편화 완화 (OOM 방지)
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo ========================================
echo  WikiArt 최고 정확도 학습
echo  ConvNeXt-XL 384 + EMA + Mixup + TTA
echo  batch=2, accum=16 (16GB VRAM)
echo ========================================

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv가 없습니다.
    exit /b 1
)

venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1

venv\Scripts\python.exe scripts\verify_data.py
if errorlevel 1 exit /b 1

venv\Scripts\python.exe training\train_best.py --config training/config_best.yaml
if errorlevel 1 (
    echo [ERROR] 학습 실패
    exit /b 1
)

echo.
echo 완료: models\convnext_xl_384_wikiart_style\best_model.pt
pause
