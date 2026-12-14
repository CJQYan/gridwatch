@echo off
REM GridWatch: set up on first run, then start the app on this computer (http://127.0.0.1:7860).
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
echo Setting up GridWatch (first run only, a few minutes)...
set "PY="
for %%V in (3.12 3.13 3.11 3.10) do (
    if not defined PY ( py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V" )
)
if not defined PY set "PY=python"
%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1
if errorlevel 1 (
    echo GridWatch needs Python 3.10 to 3.13. Install Python 3.12 from https://www.python.org/downloads/ and run this again.
    pause
    exit /b 1
)
%PY% -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Package install failed. Delete the .venv folder and try again.
    pause
    exit /b 1
)
:run
if not exist ".env" echo Note: no .env file. Copy .env.example to .env and add your keys. The Dashboard works without them.
".venv\Scripts\python.exe" app.py
pause
