@echo off
setlocal
title Kyven LTX Alpha Gen
set "PYTHONPATH=%~dp0src"
set "PYTHONNOUSERSITE=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Kyven Python is missing. Run install.cmd first.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m kyven.alpha_web --ensure-ocio %*
set "KYVEN_EXIT=%ERRORLEVEL%"
if not "%KYVEN_EXIT%"=="0" pause
exit /b %KYVEN_EXIT%
