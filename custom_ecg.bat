@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 "%~dp0ecgsyn.py" --interactive
if errorlevel 1 (
  echo.
  echo Generation failed. Check the message above.
  pause
  exit /b 1
)
echo.
echo Done. Opening the waveform preview...
start "" "%~dp0outputs\custom\ecg_preview.png"
pause
