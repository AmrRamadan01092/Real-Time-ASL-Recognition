@echo off
cd /d "%~dp0"
echo Starting ASL Web Demo UI...
start "" cmd /c "timeout /t 4 >nul && start http://127.0.0.1:7860"
".venv\Scripts\python.exe" app_ui.py
pause
