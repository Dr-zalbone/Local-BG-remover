@echo off
rem ==== Local BG Remover launcher ===========================================
rem Portable package: uses the bundled libraries in "deps\" (no install).
rem Source checkout:  creates a ".venv" and installs requirements once.
rem If no supported Python (3.12 - 3.14) is found it offers to install one.
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title Local BG Remover

call :find_python
if not defined PY (
    echo.
    echo  Local BG Remover needs Python 3.12, 3.13 or 3.14 ^(64-bit^).
    echo  Python 3.15+ is not supported yet by the AI runtime ^(onnxruntime^).
    echo.
    where winget >nul 2>&1
    if errorlevel 1 (
        echo  Please install Python 3.14 from https://www.python.org/downloads/
        echo  and run this file again.
        pause
        exit /b 1
    )
    choice /c YN /m " Install Python 3.14 now (free, from python.org via winget)"
    if errorlevel 2 exit /b 1
    winget install -e --id Python.Python.3.14 --scope user --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Programs\Python\Launcher;%LOCALAPPDATA%\Programs\Python\Python314;%PATH%"
    call :find_python
    if not defined PY (
        echo  Python was installed but could not be found yet. Close this window and run the file again.
        pause
        exit /b 1
    )
)

if exist "%~dp0deps\" (
    rem ---- portable package ----
    start "" !PYW! "%~dp0launcher.py" %*
    exit /b 0
)

rem ---- source checkout: one-time virtual environment ----
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo  First run: creating a virtual environment and installing dependencies...
    !PY! -m venv "%~dp0.venv" || goto :fail
    "%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    "%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt" || goto :fail
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0launcher.py" %*
exit /b 0

:fail
echo.
echo  Setup failed. See the messages above.
pause
exit /b 1

rem ---------------------------------------------------------------------------
:find_python
set "PY="
set "PYW="
for %%V in (3.14 3.13 3.12) do (
    if not defined PY (
        py -%%V -c "import tkinter" >nul 2>&1
        if not errorlevel 1 (
            set "PY=py -%%V"
            set "PYW=pyw -%%V"
        )
    )
)
if defined PY exit /b 0
for %%P in (python.exe) do if not "%%~$PATH:P"=="" (
    python -c "import sys,tkinter;sys.exit(0 if (3,12)<=sys.version_info[:2]<=(3,14) and sys.maxsize>2**32 else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "PY=python"
        set "PYW=pythonw"
    )
)
exit /b 0
