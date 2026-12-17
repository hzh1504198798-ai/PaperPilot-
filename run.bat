@echo off
rem PaperPilot launcher: uses the project-local .venv, creating it on first run.
rem Keep this file ASCII-only: cmd.exe mis-parses non-ASCII batch files on some code pages.
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"

if exist "%PYTHON%" goto run

echo [PaperPilot] .venv not found. Creating it and installing dependencies...
echo [PaperPilot] This first run downloads about 200 MB and takes a few minutes.
where python >nul 2>nul
if errorlevel 1 goto nopython
python -m venv .venv
if errorlevel 1 goto fail
"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto fail

:run
echo [PaperPilot] Starting on http://localhost:8501  (Ctrl+C to stop)
"%PYTHON%" -m streamlit run app.py
if errorlevel 1 goto runfail
endlocal
exit /b 0

:nopython
echo [ERROR] python was not found on PATH.
echo [ERROR] Install Python 3.11+ and tick "Add python.exe to PATH", then run this file again.
pause
endlocal
exit /b 1

:fail
echo [ERROR] Dependency installation failed. Check the network and the messages above.
pause
endlocal
exit /b 1

:runfail
echo [ERROR] Startup failed. See the messages above.
pause
endlocal
exit /b 1
