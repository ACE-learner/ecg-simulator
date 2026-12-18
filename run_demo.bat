@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Generating a synthetic ECG with the ECGSYN model...
py -3 "%~dp0ecgsyn.py" --fs 500 --beats 12 --hr 60 --hr-std 1 --noise 0 --seed 1 --out "%~dp0outputs\demo"
if errorlevel 1 (
  echo.
  echo Generation failed. Check the message above.
  pause
  exit /b 1
)
echo.
echo Done. Opening the waveform preview...
start "" "%~dp0outputs\demo\ecg_preview.png"
pause
