@echo off
cd /d "%~dp0"
py -3.11 -m venv .demo || goto failed
".demo\Scripts\python.exe" -m pip install --timeout 120 -r requirements-demo.txt || goto failed
call START-WINDOWS.bat
exit /b
:failed
echo Setup failed. Check Python 3.11 and your Internet connection.
pause
