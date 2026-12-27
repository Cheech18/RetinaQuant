@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python 3.12 environment...
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
if not exist ".venv\retinaquant-v11-installed.txt" (
  echo Installing RetinaQuant dependencies...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
  echo ready > ".venv\retinaquant-v11-installed.txt"
)
set "RETINAQUANT_ENABLE_LOCAL_FILES=1"
echo Starting local RetinaQuant...
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Install Python 3.12 and check the README.
pause
exit /b 1
