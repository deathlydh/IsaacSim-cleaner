@echo off
chcp 65001 >nul
title CleanBot S1 - Full 3D Isaac Sim 6.1 + SCADA Mission Control
cd /d "%~dp0"

echo ====================================================================
echo   CleanBot S1 - Full 3D Digital Twin (Isaac Sim 6.1 + SCADA)
echo   TCP Kit Bridge: 127.0.0.1:8227  ^|  Camera HTTP: 127.0.0.1:8765
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found in PATH.
    pause
    exit /b 1
)

python -c "import socket, sys; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.settimeout(0.4); rc = s.connect_ex(('127.0.0.1', 8227)); s.close(); sys.exit(0 if rc == 0 else 1)"
if errorlevel 1 (
    echo [INFO] Isaac Sim 6.1 live controller on 127.0.0.1:8227 not detected yet.
    echo        Start NVIDIA Isaac Sim 6.1 manually and run tools/isaac/start_cleaner.py,
    echo        then click "Проверить Isaac Sim" in SCADA or switch to Mock mode anytime.
    echo.
) else (
    echo [OK] NVIDIA Isaac Sim 6.1 controller detected on 127.0.0.1:8227!
    echo.
)

python launcher.py --mode isaac %*
if errorlevel 1 (
    echo.
    echo [ERROR] CleanBot S1 server exited with an error.
    pause
    exit /b 1
)
