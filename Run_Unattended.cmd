@echo off
setlocal
cd /d "%~dp0"
if not defined LADDER_CAMERA set "LADDER_CAMERA=0"
if not exist logs mkdir logs
if not exist site.json (
 echo First run Start_Monitor.cmd and draw the ladder zone.
 pause
 exit /b 1
)
runtime\python.exe -B supervise.py --camera "%LADDER_CAMERA%" --config site.json --detail --log logs\camera-events.csv
