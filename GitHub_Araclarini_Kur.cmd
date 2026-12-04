@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv-pixels\Scripts\python.exe" (
    echo Once Mimik_Studio_Kur.cmd dosyasini calistirin.
    pause
    exit /b 1
)
if not exist ".venv-pixels\Scripts\uv.exe" (
    ".venv-pixels\Scripts\python.exe" -m pip install "uv==0.11.19"
    if errorlevel 1 goto failed
)
if not exist ".venv-github\Scripts\python.exe" (
    ".venv-pixels\Scripts\uv.exe" venv --python 3.10 .venv-github
    if errorlevel 1 goto failed
)
".venv-pixels\Scripts\uv.exe" pip install --python .venv-github\Scripts\python.exe -r requirements-github-tools.lock.txt
if errorlevel 1 goto failed
if not exist ".venv-github-au\Scripts\python.exe" (
    ".venv-pixels\Scripts\uv.exe" venv --python 3.13.13 .venv-github-au
    if errorlevel 1 goto failed
)
".venv-pixels\Scripts\uv.exe" pip install --python .venv-github-au\Scripts\python.exe -r requirements-github-au.lock.txt
if errorlevel 1 goto failed
echo GitHub araclari kuruldu. Ilk AU analizinde model agirliklari indirilebilir.
pause
exit /b 0
:failed
echo GitHub araclari kurulumu tamamlanamadi. Yukaridaki hata mesajini kontrol edin.
pause
exit /b 1
