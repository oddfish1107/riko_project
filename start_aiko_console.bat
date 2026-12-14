@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" desktop_main.py %*
) else (
    "%USERPROFILE%\.local\bin\uv.exe" run python desktop_main.py %*
)
pause
