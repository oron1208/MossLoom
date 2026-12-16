@echo off
rem Adapted for MOSS Loom, 2026-12-16. See NOTICE.
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PY=py -3.11"
py -3.11 -I -B -c "import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32)" >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% -I -B -c "import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32)" >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 64-bit required. Install with Tcl/Tk and the launcher or add Python to PATH.
    echo https://www.python.org/downloads/release/python-3119/
    pause
    exit /b 1
)
%PY% -I -B -X utf8 -u loom_setup.py
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo Setup stopped. See README.md.
pause
exit /b %CODE%
