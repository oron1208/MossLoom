@echo off
rem Adapted for MOSS Loom, 2026-12-16. See NOTICE.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if exist "%~dp0local-env.cmd" call "%~dp0local-env.cmd"
if not defined LOOM_PYTHON set "LOOM_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%LOOM_PYTHON%" (
    echo Run install.bat or set LOOM_PYTHON and LOOM_SD_SCRIPTS. See README.md.
    pause
    exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%LOOM_PYTHON%" -B -X utf8 -u "%~dp0studio.py"
set "LOOM_CODE=%ERRORLEVEL%"
if not "%LOOM_CODE%"=="0" pause
exit /b %LOOM_CODE%
