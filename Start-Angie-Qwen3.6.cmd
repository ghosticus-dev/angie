@echo off
setlocal
cd /d "%~dp0"
set "ANGIE_SERVER_MODEL=%~dp0models\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
set "ANGIE_SERVER_MMPROJ=%~dp0models\Qwen3.6-35B-A3B\mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf"
set "ANGIE_SERVER_CONTEXT_TOKENS=16384"
set "ANGIE_CONTEXT_TOKENS=16384"
set "ANGIE_INPUT_TOKENS=12000"
set "ANGIE_RESERVE_TOKENS=4096"
set "ANGIE_SERVER_PARALLEL=1"
set "ANGIE_SERVER_GPU_LAYERS=99"
set "ANGIE_SERVER_CPU_MOE=0"
set "ANGIE_SERVER_N_CPU_MOE=33"
set "ANGIE_SERVER_MAX_WORKING_SET_GIB=12"
set "ANGIE_SERVER_CACHE_TYPE=q8_0"
set "ANGIE_SERVER_MMPROJ_OFFLOAD=0"
set "ANGIE_SERVER_UBATCH=512"
set "ANGIE_SERVER_THREADS=8"
set "ANGIE_SERVER_THREADS_BATCH=8"
if not defined ANGIE_REFLECTION_INTERVAL set "ANGIE_REFLECTION_INTERVAL=16"
if not defined ANGIE_LATENCY_GPU set "ANGIE_LATENCY_GPU=1"
rem Experimental modes remain opt-in until spatial grounding is reliable.
if not defined ANGIE_COMBINED_INFERENCE set "ANGIE_COMBINED_INFERENCE=0"
if not defined ANGIE_COMPACT_OBSERVATION set "ANGIE_COMPACT_OBSERVATION=0"
if not defined ANGIE_ADAPTIVE_VISION set "ANGIE_ADAPTIVE_VISION=0"
set "ANGIE_SERVER_STARTUP_TIMEOUT_SECONDS=180"
set "ANGIE_MODEL_TIMEOUT=180"
set "ANGIE_MODEL_INFERENCE_TIMEOUT_SECONDS=180"
set "ANGIE_MEMORY_MIN_COMMIT_HEADROOM_GIB=8"
set "ANGIE_MEMORY_WATCHDOG_INTERVAL_SECONDS=1"
set "ANGIE_MEMORY_EMERGENCY_CONSECUTIVE_SAMPLES=2"
if not exist "%ANGIE_SERVER_MODEL%" goto missing_model
if not exist "%ANGIE_SERVER_MMPROJ%" goto missing_model
if /i "%~1"=="-ModelCheck" goto model_check
echo Starting Angie Qwen3.6 35B-A3B with a 16384-token context, CPU experts and CPU vision projector...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Angie.ps1" %*
if errorlevel 1 goto failed
exit /b 0
:model_check
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\backend_check.py" --load
exit /b %errorlevel%
:missing_model
echo Angie Qwen3.6 requires the model and matching mmproj in models\Qwen3.6-35B-A3B.
:failed
pause
exit /b 1
