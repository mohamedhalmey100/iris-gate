@echo off
cd /d "%~dp0"
if "%IRIS_ADMIN_PIN%"=="" set IRIS_ADMIN_PIN=12345
echo Starting IRISGATE GUI (Admin PIN: %IRIS_ADMIN_PIN%)...
python gui.py --model iris_model.pt
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start. Make sure Python and requirements.txt are installed:
    echo         pip install -r requirements.txt
    pause
)
