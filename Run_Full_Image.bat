@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project Python was not found. Run setup.ps1 first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u train_full_image.py --evaluate %*
set "exit_code=%errorlevel%"
pause
exit /b %exit_code%
