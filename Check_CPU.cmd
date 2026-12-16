@echo off
rem Adapted for MOSS Loom, 2026-12-16. See NOTICE.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if exist "%~dp0local-env.cmd" call "%~dp0local-env.cmd"
if not defined LOOM_PYTHON set "LOOM_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%LOOM_PYTHON%" (
    echo See README.md for installation or set LOOM_PYTHON.
    pause
    exit /b 1
)
set "CUDA_VISIBLE_DEVICES="
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%LOOM_PYTHON%" -B -X utf8 -u "%~dp0manual_check.py"
set "LOOM_CODE=%ERRORLEVEL%"
pause
exit /b %LOOM_CODE%
