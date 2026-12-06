@echo off
setlocal
cd /d "%~dp0"
set "python=runtime\python.exe"
if not exist "%python%" set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
 echo Complete the Python setup in README.md first.
 pause
 exit /b 1
)
set "video=%~1"
if not defined video (
 "%python%" -B examples\restore_video.py
 if errorlevel 1 goto fail
 set "video=examples\firefighter.mp4"
)
if not exist logs mkdir logs
"%python%" -B monitor.py --source "%video%" --config firefighter_test.json --detail --log logs\firefighter-events.csv
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
