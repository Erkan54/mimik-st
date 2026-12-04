@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv-pixels\Scripts\python.exe" (
    echo Once Mimik_Studio_Kur.cmd dosyasini calistirin.
    pause
    exit /b 1
)
".venv-pixels\Scripts\python.exe" mimik_studio.py %*
if errorlevel 1 pause
