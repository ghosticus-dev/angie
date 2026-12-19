@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

rem Copy this file to Start-Angie.cmd and edit the three paths below.
rem The model and vision projector must be a compatible pair.
set "ANGIE_SERVER_EXECUTABLE=%~dp0llama\llama-server.exe"
set "ANGIE_SERVER_MODEL=%~dp0models\vision\Qwen3.5-0.8B-Q4_K_M.gguf"
set "ANGIE_SERVER_MMPROJ=%~dp0models\vision\mmproj-F16.gguf"

rem Start with CPU inference. Adjust offload for your hardware.
set "ANGIE_SERVER_GPU_LAYERS=0"
set "ANGIE_SERVER_MMPROJ_OFFLOAD=0"
set "ANGIE_SERVER_CONTEXT_TOKENS=16384"
set "ANGIE_CONTEXT_TOKENS=%ANGIE_SERVER_CONTEXT_TOKENS%"
set "ANGIE_INPUT_TOKENS=12000"
set "ANGIE_RESERVE_TOKENS=4096"
set "ANGIE_SERVER_PARALLEL=1"

if not exist ".venv\Scripts\angie.exe" (
    echo Install Angie in .venv first. See README.md.
    exit /b 1
)
if /i "%~1"=="-ModelCheck" goto model_check
if not "%~2"=="" goto usage
if /i "%~1"=="-Manual" goto manual
if /i "%~1"=="-CheckOnly" goto check
if not "%~1"=="" goto usage
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Angie.ps1"
exit /b %errorlevel%

:check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Angie.ps1" -CheckOnly
exit /b %errorlevel%

:manual
".venv\Scripts\angie.exe" run --ui --paused
exit /b %errorlevel%

:model_check
if not "%~3"=="" goto usage
if "%~2"=="" goto saved_capture
".venv\Scripts\python.exe" tools\backend_check.py --load --image "%~2"
exit /b %errorlevel%

:saved_capture
".venv\Scripts\python.exe" tools\backend_check.py --load
exit /b %errorlevel%

:usage
echo Usage: %~nx0 [-CheckOnly ^| -Manual ^| -ModelCheck [image.png]]
exit /b 2
