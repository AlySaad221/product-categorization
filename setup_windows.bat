@echo off
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv || goto :fail )
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
echo.
echo Setup finished.
pause
exit /b 0
:fail
echo Setup failed. Read the error above.
pause
exit /b 1
