@echo off
setlocal
cd /d "%~dp0"
if not defined LADDER_CAMERA set "LADDER_CAMERA=0"
if not exist logs mkdir logs
runtime\python.exe -B check_install.py
if errorlevel 1 goto error
if not "%~1"=="" (
  runtime\python.exe -B monitor.py --source "%~1" --select-zone --detail --log logs\file-events.csv
  if errorlevel 1 goto error
  exit /b 0
)
if not exist site.json (
  runtime\python.exe -B monitor.py --source "%LADDER_CAMERA%" --calibrate site.json
  if errorlevel 1 goto error
)
runtime\python.exe -B monitor.py --source "%LADDER_CAMERA%" --config site.json --detail --log logs\camera-events.csv
if errorlevel 1 goto error
exit /b 0
:error
echo Startup failed. See the error above.
pause
exit /b 1
