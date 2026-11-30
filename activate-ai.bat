@echo off
rem ============================================================
rem  Launch PyTorch (ai) environment for this repo.
rem
rem  Two hard rules for this file:
rem   1) ASCII only. cmd.exe reads .bat with the OEM codepage
rem      (936 on this box), so a UTF-8 CJK character swallows
rem      the bytes after it and corrupts the neighbouring lines.
rem      The repo path is therefore taken from %~dp0 at runtime,
rem      never written as a literal.
rem   2) CRLF line endings. An LF-only .bat makes cmd.exe
rem      misparse lines - that is what broke the previous one.
rem ============================================================

set "AI_ENV=D:\miniconda3\envs\ai"

set "PATH=%AI_ENV%;%AI_ENV%\Scripts;%AI_ENV%\Library\bin;%PATH%"
set "CONDA_PREFIX=%AI_ENV%"
set "CONDA_DEFAULT_ENV=ai"

cd /d "%~dp0"
if errorlevel 1 (
    echo   [ERROR] cannot cd into: %~dp0
    pause
    exit /b 1
)

rem --- check 1: does "python" resolve to the env interpreter? ---
set "PY_EXE="
for /f "usebackq delims=" %%i in (`python -c "import sys;print(sys.executable)" 2^>nul`) do set "PY_EXE=%%i"

if /i not "%PY_EXE%"=="%AI_ENV%\python.exe" (
    echo.
    echo   [ERROR] wrong python interpreter
    echo           got      : %PY_EXE%
    echo           expected : %AI_ENV%\python.exe
    echo           another Python sits ahead of the env in PATH
    echo.
    pause
    exit /b 1
)

rem --- check 2: is torch importable? ---
python -c "import torch;print('   Torch',torch.__version__,'| CUDA:',torch.cuda.is_available())"
if errorlevel 1 (
    echo.
    echo   [ERROR] cannot import torch, environment is broken
    echo.
    pause
    exit /b 1
)

echo.
echo   [OK] ai env ready
echo        cwd = %CD%
echo.
echo   python exercises\01_hello_torch.py    run exercise
echo   jupyter notebook                      start notebook
echo.

prompt (ai) $P$G
cmd /k
