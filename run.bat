@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

%PY% -c "import flask, numpy, matplotlib" 2>nul
if errorlevel 1 (
    echo Installing required libraries...
    %PY% -m pip install flask numpy matplotlib
)

start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5000"
%PY% app.py
pause