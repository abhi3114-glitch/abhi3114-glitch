@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
 echo Drag the original firefighter MP4 onto this launcher.
 pause
 exit /b 1
)
if not exist logs mkdir logs
runtime\python.exe -B monitor.py --source "%~1" --config firefighter_test.json --detail --log logs\firefighter-events.csv
if errorlevel 1 pause
