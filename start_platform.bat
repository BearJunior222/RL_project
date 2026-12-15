@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"

echo ============================================================
echo   BipedalWalker RL Local Testing and Visualization Platform
echo   URL: http://127.0.0.1:8765
echo ============================================================

set "PY_EXE="

REM 1. Project-local .venv created by setup_windows.bat
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

REM 2. Currently active Conda / venv environment
if not defined PY_EXE if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" set "PY_EXE=%CONDA_PREFIX%\python.exe"
)
if not defined PY_EXE if defined VIRTUAL_ENV (
    if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PY_EXE=%VIRTUAL_ENV%\Scripts\python.exe"
)

REM 3. Standard Conda "rl_project" environment across common install roots
if not defined PY_EXE (
    for %%R in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3" "D:\miniconda3" "D:\anaconda3" "D:\software\anaconda") do (
        if not defined PY_EXE if exist "%%~R\envs\rl_project\python.exe" (
            set "PY_EXE=%%~R\envs\rl_project\python.exe"
        )
    )
)

REM 4. Fallback to Conda base query if conda is in PATH
if not defined PY_EXE (
    where conda >nul 2>&1
    if !ERRORLEVEL!==0 (
        for /f "tokens=1,2*" %%A in ('conda env list 2^>nul ^| findstr /R /C:"^rl_project[ ]"') do (
            if not defined PY_EXE (
                if exist "%%B\python.exe" set "PY_EXE=%%B\python.exe"
                if exist "%%C\python.exe" set "PY_EXE=%%C\python.exe"
            )
        )
    )
)

REM 5. System PATH python (explicitly skipping Microsoft Store stub in WindowsApps)
if not defined PY_EXE (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        echo %%I | findstr /I "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%I"
        )
    )
)

if not defined PY_EXE (
    echo [Error] No usable Python environment found.
    echo Please run setup_windows.bat first, or activate your Conda environment and run:
    echo   python platform_app.py --port 8765
    pause
    exit /b 1
)

echo Using Python: %PY_EXE%
"%PY_EXE%" -c "import torch, gymnasium, Box2D, PIL" >nul 2>&1
if errorlevel 1 (
    echo [Error] Missing required dependencies ^(torch / gymnasium / Box2D / pillow^) in:
    echo   %PY_EXE%
    echo Please run setup_windows.bat once to install all dependencies automatically.
    pause
    exit /b 1
)

"%PY_EXE%" platform_app.py --port 8765 %*
pause
