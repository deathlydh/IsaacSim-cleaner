@echo off
chcp 65001 >nul
title CleanBot S1 - Autonomous Snow & Campus Cleaner (Mock 0-GPU)
cd /d "%~dp0"

echo ====================================================================
echo   CleanBot S1 - Modular Autonomous Snow ^& Campus Cleaner
echo   Mode: Autonomous Mock Stand (street_plaza Winter Snow default)
echo   Starting SCADA Backend and opening http://localhost:8000 ...
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found in PATH.
    pause
    exit /b 1
)

python launcher.py --mode mock --restart-existing %*
if errorlevel 1 (
    echo.
    echo [ERROR] CleanBot S1 server exited with an error.
    pause
    exit /b 1
)
