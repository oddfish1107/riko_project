@echo off
cd /d "%~dp0"
title Setup Google Drive ^& Launch Aiko 24/7

echo [1/2] Starting Aiko 24/7 on your desktop (System Tray + Alt+Space)...
start "" wscript.exe "%~dp0start_aiko_247.vbs"

echo [2/2] Cleaning up any stuck winget process and launching Google Drive installer...
taskkill /F /IM winget.exe >nul 2>&1

set "CACHED_SETUP=%LOCALAPPDATA%\Temp\WinGet\Google.GoogleDrive.134.0.1.0\setup.exe"
if exist "%CACHED_SETUP%" (
    echo Launching already-downloaded Google Drive installer directly...
    echo ^(Please click YES when Windows asks for Administrator permission^)
    start "" "%CACHED_SETUP%"
) else (
    echo Installing Google Drive via winget...
    echo ^(Please click YES when Windows asks for Administrator permission^)
    winget install --id Google.GoogleDrive -e --accept-package-agreements --accept-source-agreements
)

echo.
echo Done! Look at the bottom of your screen for Aiko's Line Wave greeting,
echo then try pressing Alt + Space ^(or Ctrl + Shift + Space^)!
echo Once you sign in to Google Drive, Aiko will auto-sync her memory within 45 seconds.
pause
