@echo off
chcp 65001 >nul
title CleanBot S1 - ROS 2 Humble Nav2 (WSL2) + SCADA Mission Control
cd /d "%~dp0"

echo ====================================================================
echo   CleanBot S1 - Autonomous Snow ^& Campus Cleaner
echo   1-Click Launch: WSL2 ROS 2 Humble Nav2/SLAM + SCADA Backend
echo   ROS_DOMAIN_ID: 46 ^(Bridge^) ^| 47 ^(Nav2/SLAM^)
echo   UDP Bridge: 127.0.0.1:19610 ^<-^> 127.0.0.1:19611
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found in PATH.
    pause
    exit /b 1
)

where wsl >nul 2>&1
if errorlevel 1 (
    echo [WARN] WSL2 not found in PATH. Backend will start with ros2_nav2 requested and automatic Python A* fallback.
) else (
    for /f "usebackq delims=" %%P in (`wsl -d Ubuntu-22.04 -- wslpath -a "%~dp0" 2^>nul`) do set "WSL_REPO=%%P"
    if defined WSL_REPO (
        echo [1/2] Starting WSL2 Ubuntu-22.04 ROS 2 Humble Nav2 ^& SLAM stack in a separate window...
        start "CleanBot S1 - WSL2 ROS 2 Humble Nav2" wsl -d Ubuntu-22.04 -- bash -lc "cd \"%WSL_REPO%\" && bash tools/ros/cleanbot_nav2.sh all; echo ''; echo '[CleanBot S1] WSL2 Nav2 stopped. Press Enter to close...'; read"
    ) else (
        echo [WARN] WSL2 distro Ubuntu-22.04 not detected. Continuing with automatic Python A* fallback.
    )
)

echo [2/2] Starting CleanBot S1 SCADA Backend ^(--nav-engine ros2_nav2^) on http://localhost:8000 ...
echo       UI opens immediately ^(auto-switches to 3D Isaac Sim when :8227 is online^).
echo.

python launcher.py --auto-isaac --nav-engine ros2_nav2 --restart-existing %*
if errorlevel 1 (
    echo.
    echo [ERROR] CleanBot S1 server exited with an error.
    pause
    exit /b 1
)
