@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
call "%PY%" -I -B desktop.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python and PyTorch installation. See README.md.
pause
exit /b 1
