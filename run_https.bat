@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
IF NOT EXIST "%PYTHON%" (
    echo ERROR: Project virtual environment not found at:
    echo %PYTHON%
    echo Create the .venv environment and install requirements first.
    pause
    exit /b 1
)

echo Starting Diya with HTTPS...
echo.

REM Keep the certificate valid for the current LAN IP; reuse it when possible.
echo Checking SSL certificate...
"%PYTHON%" gen_cert.py
IF ERRORLEVEL 1 (
    echo ERROR: Certificate generation failed. Check project dependencies.
    pause
    exit /b 1
)

echo.
echo =============================================
echo  Open on your mobile Chrome:
echo  Find your IP by running: ipconfig
echo  Then open: https://YOUR_IP:8501
echo  Tap "Advanced" then "Proceed" on warning
echo =============================================
echo.

"%PYTHON%" -m streamlit run app.py --server.sslCertFile=cert.pem --server.sslKeyFile=key.pem
