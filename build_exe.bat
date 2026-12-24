@echo off
REM Builds dist\VoiceCompare.exe using the virtual environment in .venv
REM Run this from the project folder (double-click or from a terminal).

if not exist ".venv\Scripts\python.exe" (
    echo Could not find .venv\Scripts\python.exe
    echo Create the virtual environment first - see README.md, section "Building the executable".
    pause
    exit /b 1
)

if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist VoiceCompare.spec del VoiceCompare.spec

REM Include Resemblyzer only when its optional dependencies were installed.
set SIMILARITY_FLAGS=
.venv\Scripts\python.exe -c "import resemblyzer" >nul 2>&1
if not errorlevel 1 set SIMILARITY_FLAGS=--collect-all resemblyzer

.venv\Scripts\python.exe -m PyInstaller --clean --onefile --windowed --name VoiceCompare --collect-all librosa --collect-all parselmouth --collect-all lazy_loader --collect-all soundfile %SIMILARITY_FLAGS% --hidden-import webrtcvad Voice_Compare_GUI.py

if errorlevel 1 (
    echo.
    echo Build failed. Check the error messages above.
    pause
    exit /b 1
)

echo.
echo Done. The executable is in the dist folder.
pause
