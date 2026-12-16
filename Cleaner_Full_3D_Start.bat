@echo off
chcp 65001 >nul
title CleanBot S1 - Full 3D System (Isaac Sim 6.1 + SCADA)
cd /d "%~dp0"

echo ====================================================================
echo   CleanBot S1 - Full 3D Autonomous Snow ^& Campus Cleaner
echo   1-Click Launch: NVIDIA Isaac Sim 6.1 + SCADA Mission Control
echo   Kit :8226  ^|  Live Bridge :8227  ^|  Camera HTTP :8765
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found in PATH.
    pause
    exit /b 1
)

python -c "import socket, sys; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.settimeout(0.35); rc = s.connect_ex(('127.0.0.1', 8227)); s.close(); sys.exit(0 if rc == 0 else 1)"
if errorlevel 1 (
    if exist "%~dp0start_cleaner_3d.bat" (
        echo [1/2] Starting NVIDIA Isaac Sim 6.1 ^(CleanBot S1, bridge :8227, Kit :8226^) in a separate window...
        start "NVIDIA Isaac Sim 6.1 - CleanBot S1" cmd /c "%~dp0start_cleaner_3d.bat"
    ) else (
        echo [WARN] start_cleaner_3d.bat not found in %~dp0. Starting SCADA Mission Control only.
    )
) else (
    echo [1/2] NVIDIA Isaac Sim 6.1 ^(127.0.0.1:8227^) is already running.
)

echo [2/2] Starting CleanBot S1 SCADA Backend and opening http://localhost:8000 ...
echo       UI opens immediately and will auto-switch to 3D Isaac Sim as soon as :8227 is ready.
echo.

python launcher.py --auto-isaac --restart-existing %*
if errorlevel 1 (
    echo.
    echo [ERROR] CleanBot S1 server exited with an error.
    pause
    exit /b 1
)
