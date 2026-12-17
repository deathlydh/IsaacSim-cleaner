@echo off
chcp 65001 >nul
title CleanBot S1 - Unified SCADA Mission Control (1-Click Launcher)
cd /d "%~dp0"

echo ====================================================================
echo   CleanBot S1 - Modular Autonomous Snow ^& Campus Cleaner
echo   Unified 1-Click Launcher: Web UI + SCADA Backend (http://localhost:8000)
echo --------------------------------------------------------------------
echo   Open the "Службы" (Services) panel in the top bar of the Web UI
echo   to start/stop local companion services on demand with auto-pickup:
echo     - NVIDIA Isaac Sim 6.1   (Kit :8227, Camera :8765 -^> Isaac 3D)
echo     - WSL2 ROS 2 Nav2        (UDP :19610/:19611 -^> ROS 2 Nav2)
echo     - RViz2                  (ROS_DOMAIN_ID=47 visualization)
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found in PATH.
    pause
    exit /b 1
)

set "CLEANBOT_ALLOW_REAL_SPAWN=1"

echo [1/1] Starting CleanBot S1 SCADA Backend and opening http://localhost:8000 ...
echo       UI boots immediately in Mock 0-GPU mode and auto-attaches to
echo       Isaac Sim (:8227) and WSL2 ROS 2 Nav2 (:19610/:19611) when started.
echo.

python launcher.py --auto-isaac --restart-existing %*
if errorlevel 1 (
    echo.
    echo [ERROR] CleanBot S1 server exited with an error.
    pause
    exit /b 1
)
