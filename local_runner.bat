@echo off
title Homiq
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found in this folder.
    echo Create it first:
    echo   python -m venv .venv
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo Starting Homiq at http://127.0.0.1:7860
echo Press Ctrl+C to stop the server.
echo.

rem Open the browser after 3 seconds, so the server has time to start
start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:7860 & exit"

uvicorn app.main:app --reload --port 7860

pause