@echo off
REM ============================================================
REM  Fraud Sentinel - one-command local launcher (Windows)
REM  Double-click this file. First run installs the dependencies
REM  into a local .venv folder; every later run starts instantly.
REM ============================================================
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation, then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment...
  python -m venv .venv
)

echo [2/3] Installing requirements ^(first run only^)...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt

echo [3/3] Starting Fraud Sentinel at http://localhost:8501 ...
start "" http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
endlocal
