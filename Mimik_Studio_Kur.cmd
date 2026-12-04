@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv-pixels\Scripts\python.exe" (
    py -3.10 -m venv .venv-pixels
    if errorlevel 1 goto failed
)
".venv-pixels\Scripts\python.exe" -m pip install --upgrade "pip==26.3"
if errorlevel 1 goto failed
".venv-pixels\Scripts\python.exe" -m pip install "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto failed
".venv-pixels\Scripts\python.exe" -m pip install -r requirements-studio.lock.txt
if errorlevel 1 goto failed
".venv-pixels\Scripts\python.exe" -c "import torch, mediapipe, PySide6; print('Kurulum tamam. GPU:', torch.cuda.is_available())"
if errorlevel 1 goto failed
echo Mimik_Studio_Baslat.cmd dosyasini acabilirsiniz.
pause
exit /b 0
:failed
echo Kurulum tamamlanamadi. Yukaridaki hata mesajini kontrol edin. Python 3.10 x64 gereklidir.
pause
exit /b 1
