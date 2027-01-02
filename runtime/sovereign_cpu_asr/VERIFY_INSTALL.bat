@echo off
setlocal
cd /d "%~dp0"

echo.
echo SOVEREIGN CPU ASR - PHYSICAL DEVICE CHECK
echo This test runs locally. Your audio is not uploaded and the transcript is not shown or saved.
echo Use a clear 10-60 second speech recording in one of the seven supported languages.
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python was not found on PATH. Install Python 3.10 or newer.
  pause
  exit /b 1
)
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo ERROR: Could not install the runtime dependency. Check your Python/pip setup.
  pause
  exit /b 1
)

set /p AUDIO=Enter the full audio file path (do not add quotes): 
if not defined AUDIO (
  echo ERROR: No audio path entered.
  pause
  exit /b 1
)
if not exist "%AUDIO%" (
  echo ERROR: Audio file not found: %AUDIO%
  pause
  exit /b 1
)

echo.
echo Supported codes: as=Assamese, bn=Bengali, gu=Gujarati, hi=Hindi, mr=Marathi, or=Odia, pa=Punjabi
set /p LANG=Enter the language code spoken in the recording: 

python verify_install.py --audio "%AUDIO%" --language "%LANG%" --threads 2 --beam 1
if errorlevel 1 (
  echo.
  echo The device check did not pass. Copy the error message and share it for troubleshooting.
  pause
  exit /b 1
)

echo.
echo Device check passed. The report is sovereign-device-report.json.
pause
exit /b 0
