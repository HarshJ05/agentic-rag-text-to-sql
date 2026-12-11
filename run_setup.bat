@echo off
REM One-click setup + launch for Windows.
REM Double-click this file. First run takes 3-6 minutes (installing packages + building the index).
REM Everything it does is written to setup_log.txt in this folder.

cd /d "%~dp0"
REM Keep the virtual environment OUTSIDE OneDrive so OneDrive doesn't sync thousands of package files
set "VENV=%USERPROFILE%\review-rag-venv"
set "LOG=%~dp0setup_log.txt"

echo ==== Setup started %date% %time% ==== > "%LOG%"

echo [1/5] Checking Python...
python --version >> "%LOG%" 2>&1
if errorlevel 1 goto :nopython

if not exist ".env" goto :noenv

if exist "%VENV%\Scripts\activate.bat" goto :activate
echo [2/5] Creating virtual environment...
python -m venv "%VENV%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

:activate
call "%VENV%\Scripts\activate.bat"

echo [3/5] Installing packages - this can take a few minutes...
python -m pip install --upgrade pip >> "%LOG%" 2>&1
pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

if exist "data\shop.db" goto :index
python data\generate_data.py >> "%LOG%" 2>&1

:index
if exist "index\index.faiss" goto :launch
echo [4/5] Building the review index with Gemini embeddings - about 1-2 minutes, it pauses for the free-tier limit...
python build_index.py >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

:launch
echo ==== Setup finished OK %date% %time% ==== >> "%LOG%"
echo [5/5] Starting the app. It will open in your browser. Keep this window open; close it to stop the app.
streamlit run app.py
goto :eof

:nopython
echo Python was not found. >> "%LOG%"
echo.
echo Python was not found. Install Python 3.10 or newer from https://www.python.org/downloads/
echo During install, tick "Add Python to PATH". Then double-click this file again.
pause
goto :eof

:noenv
echo .env file missing >> "%LOG%"
echo.
echo The .env file with your GOOGLE_API_KEY is missing from this folder.
pause
goto :eof

:fail
echo ==== Setup FAILED %date% %time% ==== >> "%LOG%"
echo.
echo Something failed. Details are in setup_log.txt in this folder.
echo Check the log for the error message.
pause
