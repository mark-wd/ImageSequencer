@echo off
setlocal

set "ROOT=%~dp0"
rem Resolve python from PATH only, so a python.exe or python.bat placed in this folder is never run.
set "NoDefaultCurrentDirectoryInExePath=1"
cd /d "%ROOT%" || goto :error_cd

set "APP_ENTRY=image_sequencer.py"
set "REQ_FILE=main\requirements.txt"

if not exist "%APP_ENTRY%" (
  echo [ImageSequencer] Entry point not found:
  echo   "%APP_ENTRY%"
  goto :error
)

python "%APP_ENTRY%"
if errorlevel 1 (
  echo.
  echo [ImageSequencer] Launch failed.
  echo Install dependencies with:
  echo   pip install -r "%REQ_FILE%"
  goto :error
)

exit /b 0

:error_cd
echo [ImageSequencer] Could not access project directory.

:error
echo.
pause
exit /b 1
