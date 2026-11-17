@echo off
title DeltaCam - Real-Time Human Detection & Alert
cd /d "%~dp0"

echo ========================================================
echo   DeltaCam - Local Real-Time Human Detection with Alert
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Error: Local virtual environment (.venv) not found.
    echo Please make sure the local .venv is initialized.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" detector.py
pause
