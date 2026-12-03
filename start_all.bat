@echo off
TITLE Trading System Fleet Launcher
COLOR 0A

echo ==============================================================
echo           TRADING SUITE AND DUAL CHALLENGE LAUNCHER
echo ==============================================================
echo.

cd /d "%~dp0"

:: 1. Detect Python executable (prefer local virtualenv)
IF EXIST "%~dp0.venv\Scripts\python.exe" (
    SET "PY_CMD=%~dp0.venv\Scripts\python.exe"
    echo [OK] Using virtual environment Python: .venv\Scripts\python.exe
) ELSE (
    SET "PY_CMD=python"
    echo [WARNING] .venv not found. Falling back to system python.
)

:: 2. Check if frontend node_modules exist
IF NOT EXIST "%~dp0frontend\node_modules" (
    echo [INFO] Installing frontend dependencies first...
    cd /d "%~dp0frontend"
    call npm install
    cd /d "%~dp0"
)

echo.
echo Launching services in dedicated windows:
echo   [1/4] API Server            - http://localhost:8000
echo   [2/4] Dual Challenge Fleet  - CISD + Liquidity Transfer
echo   [3/4] Live Market Scanner   - Real-time exchange streams
echo   [4/4] Frontend Dashboard    - http://localhost:5173
echo.
echo ==============================================================

:: 1. Launch API Server (Port 8000)
start "API Server [Port 8000]" cmd /k "title API Server [Port 8000] && cd /d "%~dp0" && "%PY_CMD%" api_server.py"

:: 2. Launch Dual Challenge Fleet
start "Challenge Fleet [CISD + Liquidity Transfer]" cmd /k "title Challenge Fleet && cd /d "%~dp0" && "%PY_CMD%" run_challenge_fleet.py"

:: 3. Launch Live Scanner
start "Live Market Scanner" cmd /k "title Live Market Scanner && cd /d "%~dp0" && "%PY_CMD%" live_scanner.py"

:: 4. Launch Frontend Dashboard (Vite)
start "Dashboard Frontend [Vite]" cmd /k "title Dashboard Frontend [Vite] && cd /d "%~dp0frontend" && npm run dev"

echo.
echo [OK] All 4 trading system instances successfully launched!
echo [OK] Opening dashboard in default browser: http://localhost:5173
echo.

:: Automatically open the dashboard in browser after a brief delay
ping 127.0.0.1 -n 3 >nul
start http://localhost:5173

pause
