@echo off
setlocal
chcp 65001 >nul
if exist "%~dp0cleaner.local.bat" call "%~dp0cleaner.local.bat"
if not defined CLEANER_ISAAC_DIR set "CLEANER_ISAAC_DIR=D:\isaacsim"
if not exist "%CLEANER_ISAAC_DIR%\isaac-sim.bat" (
    echo [ERROR] NVIDIA Isaac Sim 6.1 not found at "%CLEANER_ISAAC_DIR%\isaac-sim.bat".
    echo         Set CLEANER_ISAAC_DIR or create cleaner.local.bat pointing to your Isaac Sim folder.
    pause
    exit /b 1
)
cd /d "%~dp0"
if not "%CD: =%"=="%CD%" (
    echo [ERROR] Move this repository to a path without spaces for Kit --exec.
    echo         Current path: %CD%
    pause
    exit /b 1
)
set "CLEANBOT_PROJECT_ROOT=%CD%"
set "CLEANER_SITE=street_plaza"
if /i "%~1"=="campus_hall" set "CLEANER_SITE=campus_hall"
if /i "%~1"=="street_plaza" set "CLEANER_SITE=street_plaza"
set "CLEANBOT_SITE_ID=%CLEANER_SITE%"
title NVIDIA Isaac Sim 6.1 - CleanBot S1 (%CLEANER_SITE%)
if not exist "%~dp0scenes\%CLEANER_SITE%.usda" (
    echo [ERROR] Missing scene file: "%~dp0scenes\%CLEANER_SITE%.usda".
    pause
    exit /b 1
)
echo ====================================================================
echo   NVIDIA Isaac Sim 6.1 - CleanBot S1 3D Digital Twin
echo   Scene: scenes\%CLEANER_SITE%.usda
echo   Kit python_server: 127.0.0.1:8226
echo   LiveCleanerController: 127.0.0.1:8227  ^|  Camera HTTP: 127.0.0.1:8765
echo ====================================================================
echo.
call "%CLEANER_ISAAC_DIR%\isaac-sim.bat" --enable isaacsim.code_editor.python_server --/exts/isaacsim.code_editor.python_server/port=8226 --exec "%~dp0tools\isaac\run_in_kit.py %~dp0tools\isaac\start_cleaner.py site_id=%CLEANER_SITE%"
exit /b %errorlevel%
