@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo SOVEREIGN CPU ASR - Windows x64
echo Offline speech recognition: Assamese, Bengali, Hindi and Odia
echo.

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ERROR: FFmpeg was not found on PATH.
  echo Install it, reopen this window, then retry.
  echo Example: winget install Gyan.FFmpeg
  pause
  exit /b 1
)

where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
  if errorlevel 1 (
    echo ERROR: Python 3.10 or newer is required.
    pause
    exit /b 1
  )
  if not exist ".venv\Scripts\python.exe" (
    echo Creating local Python environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :failed
  )
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Python 3.10 or newer was not found.
    echo Install Python and ensure python is on PATH.
    pause
    exit /b 1
  )
  python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
  if errorlevel 1 (
    echo ERROR: Python 3.10 or newer is required.
    pause
    exit /b 1
  )
  if not exist ".venv\Scripts\python.exe" (
    echo Creating local Python environment...
    python -m venv .venv
    if errorlevel 1 goto :failed
  )
)

echo Installing the pinned Python dependency...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Language codes: as=Assamese, bn=Bengali, hi=Hindi, or=Odia
set /p AUDIO=Enter full audio file path (without surrounding quotes): 
if not defined AUDIO (
  echo ERROR: No audio path was entered.
  goto :failed
)
if not exist "%AUDIO%" (
  echo ERROR: Audio file not found: %AUDIO%
  goto :failed
)
set /p LANG=Enter language code (as/bn/hi/or): 
if /i not "%LANG%"=="as" if /i not "%LANG%"=="bn" if /i not "%LANG%"=="hi" if /i not "%LANG%"=="or" (
  echo ERROR: Unsupported language code.
  goto :failed
)

echo.
echo Running local CPU recognition...
".venv\Scripts\python.exe" run_sov_cpu_asr.py --audio "%AUDIO%" --language "%LANG%" --threads 2 --beam 4
if errorlevel 1 goto :failed

echo.
echo Recognition finished.
pause
exit /b 0

:failed
echo.
echo Setup or recognition failed. Fix the issue shown above and retry.
pause
exit /b 1
