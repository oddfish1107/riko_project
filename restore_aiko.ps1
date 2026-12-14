<#
.SYNOPSIS
    1-Click Recovery & Setup Script for Aiko 24/7 after a Windows Reset.
.DESCRIPTION
    Run this script anytime after reinstalling/resetting Windows C:\:
    1. Installs `uv` & Python 3.12 virtual environment into D:\Aiko\.venv
    2. Checks/installs Google Drive for Desktop (optional)
    3. Restores the newest SQLite memory snapshot from Google Drive or D:\Aiko_Memory_Backup
    4. Re-registers Aiko 24/7 in Windows Startup (System Tray + Alt+Space Line Wave)
    5. Launches Aiko 24/7 immediately
#>
$ErrorActionPreference = "Stop"
$AikoRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $AikoRoot

Write-Host "=== Aiko 24/7 Post-Reset Recovery & Setup ===" -ForegroundColor Cyan
Write-Host "Project directory: $AikoRoot"

# 1. Ensure uv is installed on C:\Users\<you>\.local\bin
$uvExe = "$env:USERPROFILE\.local\bin\uv.exe"
if (-not (Test-Path $uvExe)) {
    Write-Host "[1/5] Installing uv package manager..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
} else {
    Write-Host "[1/5] uv already installed: $(& $uvExe --version)" -ForegroundColor Green
}

# 2. Optionally install Google Drive for Desktop if missing
$gdriveInstalled = (Test-Path "C:\Program Files\Google\Drive File Stream") -or (Test-Path "$env:LOCALAPPDATA\Google\DriveFS")
if (-not $gdriveInstalled) {
    Write-Host "[2/5] Google Drive for Desktop not detected. Installing via winget..." -ForegroundColor Yellow
    try {
        winget install --id Google.GoogleDrive -e --accept-package-agreements --accept-source-agreements
    } catch {
        Write-Host "      (Skipped winget Google Drive install - you can install/sign in manually anytime)" -ForegroundColor DarkYellow
    }
} else {
    Write-Host "[2/5] Google Drive for Desktop detected." -ForegroundColor Green
}

# 3. Sync Python 3.12 + dependencies
Write-Host "[3/5] Syncing Python 3.12 virtual environment (.venv)..." -ForegroundColor Yellow
& $uvExe sync --python 3.12

# 4. Initialize/restore memory & register 24/7 Windows Startup
Write-Host "[4/5] Verifying/restoring SQLite memory snapshot & registering 24/7 Windows Startup..." -ForegroundColor Yellow
& "$AikoRoot\.venv\Scripts\python.exe" -c "from riko.config import load_config; from riko import memory; memory.init_memory(load_config())"
& "$AikoRoot\.venv\Scripts\python.exe" "$AikoRoot\desktop_main.py" --enable-autostart

# 5. Launch Aiko 24/7 silently into the System Tray
Write-Host "[5/5] Launching Aiko 24/7 into the System Tray..." -ForegroundColor Green
Start-Process "wscript.exe" -ArgumentList "`"$AikoRoot\start_aiko_247.vbs`""
Write-Host "`nDone! Aiko is active in your System Tray. Press Alt+Space (or Ctrl+Shift+A) anytime to talk!" -ForegroundColor Cyan
