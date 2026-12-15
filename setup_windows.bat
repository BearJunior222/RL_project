@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"

echo ============================================================
echo   RL_project Windows One-Click Setup (CPU / Optional CUDA)
echo   Usage:
echo     setup_windows.bat          (fast CPU install ~180 MB)
echo     setup_windows.bat --cuda   (NVIDIA GPU CUDA 12.1 install)
echo ============================================================

set "USE_CUDA=0"
if /I "%~1"=="--cuda" set "USE_CUDA=1"

REM --- Path A: Prefer Conda if available (zero C++ compiler needed for Box2D) ---
where conda >nul 2>&1
if %ERRORLEVEL%==0 (
    echo [1/3] Conda detected! Using conda-forge prebuilt pybox2d ^(zero C++ compilation^)...
    call conda env list | findstr /R /C:"^rl_project[ ]" >nul 2>&1
    if errorlevel 1 (
        echo Creating Conda environment "rl_project" ^(Python 3.10^)...
        call conda create -y -n rl_project python=3.10 -c conda-forge pybox2d pygame numpy pillow matplotlib imageio
        if errorlevel 1 (
            echo [Error] Failed to create Conda environment. Check network / Conda config.
            pause
            exit /b 1
        )
    ) else (
        echo Conda environment "rl_project" already exists. Updating packages...
        call conda install -y -n rl_project -c conda-forge pybox2d pygame numpy pillow matplotlib imageio
    )

    echo [2/3] Installing gymnasium and PyTorch into Conda env "rl_project"...
    call conda run -n rl_project pip install --prefer-binary "gymnasium>=0.29.0"
    if "%USE_CUDA%"=="1" (
        call conda run -n rl_project pip install "torch>=2.0.0,<2.6.0" --index-url https://download.pytorch.org/whl/cu121
    ) else (
        call conda run -n rl_project pip install "torch>=2.0.0,<2.6.0" --index-url https://download.pytorch.org/whl/cpu
    )
    if errorlevel 1 (
        echo [Error] PyTorch installation failed.
        pause
        exit /b 1
    )

    echo [3/3] Running end-to-end environment self-check...
    call conda run -n rl_project python -c "import torch, gymnasium as gym, Box2D, PIL; from train import *; ag = torch.load('tqc.model', map_location='cpu', weights_only=False); env = gym.make('BipedalWalker-v3', hardcore=True); s, _ = env.reset(seed=1); a = ag.select_action(s, eval=True); env.step(a); env.close(); print('[OK] Self-check passed! torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'action_shape=', a.shape)"
    if errorlevel 1 (
        echo [Error] Self-check failed. Please inspect the error above.
        pause
        exit /b 1
    )
    echo.
    echo ============================================================
    echo   Setup complete! Double-click start_platform.bat to launch.
    echo ============================================================
    pause
    exit /b 0
)

REM --- Path B: Pure Python venv fallback (skip broken WindowsApps Store stub) ---
set "SYS_PY="
for /f "delims=" %%I in ('where python 2^>nul') do (
    echo %%I | findstr /I "WindowsApps" >nul
    if errorlevel 1 (
        if not defined SYS_PY set "SYS_PY=%%I"
    )
)

if not defined SYS_PY (
    echo [Error] No real Python or Conda found on this PC.
    echo Please install Miniconda ^(recommended, zero C++ compilation for Box2D^):
    echo   https://docs.conda.io/en/latest/miniconda.html
    pause
    exit /b 1
)

echo [1/3] Using system Python: %SYS_PY%
if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment .venv ...
    "%SYS_PY%" -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create .venv.
        pause
        exit /b 1
    )
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip wheel

echo [2/3] Installing PyTorch and prebuilt binary dependencies...
if "%USE_CUDA%"=="1" (
    "%VENV_PY%" -m pip install "torch>=2.0.0,<2.6.0" --index-url https://download.pytorch.org/whl/cu121
) else (
    "%VENV_PY%" -m pip install "torch>=2.0.0,<2.6.0" --index-url https://download.pytorch.org/whl/cpu
)
"%VENV_PY%" -m pip install --prefer-binary "numpy>=1.22.0,<2.0.0" "gymnasium>=0.29.0" "pygame-ce>=2.5.0" "pillow>=9.0.0" "matplotlib>=3.6.0" "imageio>=2.30.0"

REM Try prebuilt Box2D first; fallback to swig + box2d-py if needed
"%VENV_PY%" -m pip install --only-binary=:all: "Box2D>=2.3.10" >nul 2>&1
if errorlevel 1 (
    echo Prebuilt Box2D wheel unavailable for this Python version; trying swig + gymnasium[box2d]...
    "%VENV_PY%" -m pip install swig
    "%VENV_PY%" -m pip install --prefer-binary "gymnasium[box2d]>=0.29.0"
)

echo [3/3] Running end-to-end environment self-check...
"%VENV_PY%" -c "import torch, gymnasium as gym, Box2D, PIL; from train import *; ag = torch.load('tqc.model', map_location='cpu', weights_only=False); env = gym.make('BipedalWalker-v3', hardcore=True); s, _ = env.reset(seed=1); a = ag.select_action(s, eval=True); env.step(a); env.close(); print('[OK] Self-check passed! torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'action_shape=', a.shape)"
if errorlevel 1 (
    echo.
    echo [Error] Box2D or PyTorch self-check failed.
    echo On Windows without Visual C++ Build Tools, installing Miniconda and re-running setup_windows.bat is strongly recommended.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Setup complete! Double-click start_platform.bat to launch.
echo ============================================================
pause
