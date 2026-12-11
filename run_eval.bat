@echo off
REM Runs the accuracy test (15 questions). Run run_setup.bat once before this.
REM Results are saved to eval_results.txt in this folder.
cd /d "%~dp0"
call "%USERPROFILE%\review-rag-venv\Scripts\activate.bat"
echo Running accuracy test - takes 2-4 minutes...
python -m eval.run_eval > eval_results.txt 2>&1
type eval_results.txt
echo.
echo Saved to eval_results.txt
pause
