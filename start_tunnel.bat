@echo off
setlocal
cd /d "%~dp0"

where cloudflared >nul 2>nul
if errorlevel 1 (
    echo ERROR: cloudflared is not installed or not on PATH.
    echo Download from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
    pause
    exit /b 1
)

echo Starting Cloudflare Quick Tunnel to http://127.0.0.1:8000 ...
echo NOTE: Set PUBLIC_READONLY_LIVEOPS=true and ADMIN_TOKEN in .env before exposing publicly.
cloudflared tunnel --url http://127.0.0.1:8000
