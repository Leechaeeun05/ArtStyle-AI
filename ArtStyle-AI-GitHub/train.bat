@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo  WikiArt ConvNeXt-Tiny 학습 시작
echo ========================================

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv가 없습니다. 먼저 requirements.txt를 설치하세요.
    exit /b 1
)

if not exist "D:\dl_project_data\wikiart\classes.csv" (
    echo [ERROR] D:\dl_project_data\wikiart\classes.csv 가 없습니다.
    echo archive.zip 압축 해제가 완료될 때까지 기다려주세요.
    exit /b 1
)

echo [1/2] 데이터 검증...
venv\Scripts\python.exe scripts\verify_data.py
if errorlevel 1 exit /b 1

echo.
venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU not available'; print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1

echo.
echo [2/2] 파인튜닝 시작...
venv\Scripts\python.exe training\finetune_convnext_wikiart.py
if errorlevel 1 (
    echo [ERROR] 학습 실패
    exit /b 1
)

echo.
echo ========================================
echo  학습 완료!
echo  모델: models\convnext_tiny_wikiart_style\best_model.pt
echo  웹 실행: run_server.bat
echo ========================================
pause
