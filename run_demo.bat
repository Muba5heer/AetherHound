@echo off
setlocal
cd /d "%~dp0"

set "PY="
if exist "%USERPROFILE%\radioconda\python.exe" set "PY=%USERPROFILE%\radioconda\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\radioconda\python.exe" set "PY=%LOCALAPPDATA%\radioconda\python.exe"
if not defined PY if exist "C:\ProgramData\radioconda\python.exe" set "PY=C:\ProgramData\radioconda\python.exe"
if not defined PY (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        set "PY=%%I"
        goto :found
    )
    echo [ERROR] Python / Radioconda not found. Please install Radioconda or add Python to PATH.
    pause
    exit /b 1
)

:found
echo [AetherHound] Using Python: %PY%
"%PY%" cpp\build.py >nul 2>&1
"%PY%" main.py demo %*
endlocal
