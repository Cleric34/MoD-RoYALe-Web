@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   MoD-RoYALe — Hackathon Demo Launcher
echo ============================================

if exist ".venv\Scripts\activate.bat" (
    echo [1/6] Activating .venv...
    call ".venv\Scripts\activate.bat"
) else (
    echo [1/6] Using system Python environment...
)

echo [2/6] Checking Python dependencies...
python -c "import fastapi, uvicorn, torch, google.genai, dotenv" 2>nul
if errorlevel 1 (
    echo ERROR: Missing Python dependencies. Run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo [3/6] Checking model checkpoints and logs...
if exist "checkpoints\agent_epoch_50.pt" (
    echo   PPO checkpoint found: checkpoints\agent_epoch_50.pt
) else if exist "checkpoints\*.pt" (
    echo   Model checkpoint found in checkpoints\
) else (
    echo   WARNING: No .pt checkpoint found. Arena will use scripted fallback; LIVE OPS bot disabled.
)
if exist "checkpoints\card_cnn.pt" echo   Perception card classifier found: checkpoints\card_cnn.pt
if exist "checkpoints\unit_detector.pt" echo   Perception unit detector found: checkpoints\unit_detector.pt
if exist "logs\metrics.json" echo   Training logs found: logs\metrics.json

echo [4/6] Checking Gemini configuration...
python -c "import os; from dotenv import load_dotenv; load_dotenv(); print('  GEMINI_API_KEY configured:', bool(os.environ.get('GEMINI_API_KEY')), '| Model:', os.environ.get('GEMINI_MODEL'))"

echo [5/6] Checking ADB and scrcpy...
where adb >nul 2>nul && (adb version | findstr /b "Android") || echo   WARNING: adb not found on PATH (LIVE OPS phone mode unavailable).
where scrcpy >nul 2>nul && echo   scrcpy found on PATH || echo   WARNING: scrcpy not found on PATH.

echo [6/6] Starting FastAPI server on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
uvicorn server:app --host 127.0.0.1 --port 8000
