@echo off
REM Pre-answers the 6 demo questions so they appear instantly in the app.
cd /d "%~dp0"
call "%USERPROFILE%\review-rag-venv\Scripts\activate.bat"
echo Pre-answering the demo questions - takes 1-3 minutes...
python warm_cache.py
pause
