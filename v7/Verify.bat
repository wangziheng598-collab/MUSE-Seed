@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
call "%PY%" -I -B verify.py
if errorlevel 1 goto failed
call "%PY%" -I -B benchmark.py
if errorlevel 1 goto failed
call "%PY%" -I -B desktop.py --test
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Check Python and PyTorch installation. See README.md.
pause
exit /b 1
