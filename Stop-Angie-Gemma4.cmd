@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Stop-Angie.ps1"
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
