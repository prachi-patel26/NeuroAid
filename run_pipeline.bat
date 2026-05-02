@echo off
REM ==============================================================
REM NeuroAid — Full Training Pipeline Runner (Windows)
REM ==============================================================
REM Downloads/verifies datasets, then trains all stages sequentially.
REM
REM Usage:
REM   run_pipeline.bat                          Run everything
REM   run_pipeline.bat --branch audio           Only audio stages
REM   run_pipeline.bat --skip-download          Skip download step
REM   run_pipeline.bat --wandb-key YOUR_KEY     Pass W&B API key
REM   run_pipeline.bat --dry-run                Show stages, don't run
REM ==============================================================

setlocal enabledelayedexpansion

echo.
echo ================================================================
echo            NeuroAid Training Pipeline v2.0
echo ================================================================
echo.

REM --- Parse arguments ---
set BRANCH=all
set SKIP_DOWNLOAD=false
set DRY_RUN=false
set WANDB_KEY=
set EXTRA_ARGS=

:parse_args
if "%~1"=="" goto end_parse
if "%~1"=="--branch" (
    set BRANCH=%~2
    shift
    shift
    goto parse_args
)
if "%~1"=="--skip-download" (
    set SKIP_DOWNLOAD=true
    shift
    goto parse_args
)
if "%~1"=="--dry-run" (
    set DRY_RUN=true
    set EXTRA_ARGS=!EXTRA_ARGS! --dry-run
    shift
    goto parse_args
)
if "%~1"=="--wandb-key" (
    set WANDB_KEY=%~2
    shift
    shift
    goto parse_args
)
echo Unknown argument: %~1
exit /b 1
:end_parse

REM --- Find project root ---
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"
echo Project root: %SCRIPT_DIR%

REM --- Check Python ---
set PYTHON=python
%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.8+.
    exit /b 1
)

for /f "delims=" %%v in ('%PYTHON% --version 2^>^&1') do echo Python: %%v

REM --- Activate venv if exists ---
if exist "venv\Scripts\activate.bat" (
    echo Activating venv...
    call venv\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo Activating .venv...
    call .venv\Scripts\activate.bat
)

REM --- Set W&B key ---
if not "%WANDB_KEY%"=="" (
    set WANDB_API_KEY=%WANDB_KEY%
    echo W^&B API key set.
)

REM ==============================================================
REM STEP 1: Download & Verify Datasets
REM ==============================================================
if "%SKIP_DOWNLOAD%"=="true" (
    echo Skipping download ^(--skip-download^)
    goto step2
)

echo.
echo ================================================================
echo   STEP 1: Dataset Download ^& Verification
echo ================================================================

echo Current dataset status:
%PYTHON% -m src.data.download --list

echo.
echo Downloading open-access datasets...
%PYTHON% -m src.data.download --open-only

echo Dataset verification complete.

:step2
REM ==============================================================
REM STEP 2: Run Training
REM ==============================================================
echo.
echo ================================================================
echo   STEP 2: Training Pipeline ^(branch: %BRANCH%^)
echo ================================================================

set TRAIN_CMD=%PYTHON% -m src.training.train_all --branch %BRANCH%

if not "%WANDB_KEY%"=="" (
    set TRAIN_CMD=!TRAIN_CMD! --wandb-key %WANDB_KEY%
)

if "%DRY_RUN%"=="true" (
    set TRAIN_CMD=!TRAIN_CMD! --dry-run
)

echo Running: !TRAIN_CMD!
echo.
!TRAIN_CMD!

if errorlevel 1 (
    echo.
    echo ERROR: Training failed. Check the logs above.
    exit /b 1
)

REM ==============================================================
REM DONE
REM ==============================================================
echo.
echo ================================================================
echo            Pipeline Complete
echo ================================================================
echo.
echo Check results: https://wandb.ai
echo Model checkpoints: %SCRIPT_DIR%models\

endlocal
