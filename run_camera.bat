@echo off
cd /d "%~dp0"
echo Starting Real-Time ASL Webcam Recognition...
".venv\Scripts\python.exe" src\realtime_app.py
pause
