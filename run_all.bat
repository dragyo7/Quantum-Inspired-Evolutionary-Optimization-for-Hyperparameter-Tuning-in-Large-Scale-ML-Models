@echo off
rem Runs the remaining experiments in order. Safe to start again after a crash: each step skips finished runs.
rem Keep this window open and the laptop plugged in. Takes about 18 hours from scratch.
cd /d "%~dp0"
set PYTHONWARNINGS=ignore
echo [%date% %time%] study >> results_study\run.log
python -u run_study.py >> results_study\run.log 2>&1 || goto fail
python run_study.py --report > nul 2>&1
echo [%date% %time%] dehb >> results_study\dehb.log
python -u run_dehb.py >> results_study\dehb.log 2>&1 || goto fail
if not exist results_benchmark\posthoc_step.md python -u posthoc_step.py > results_benchmark\posthoc_step.log 2>&1 || goto fail
echo ALL DONE. Results: results_study\summary.md, results_study\dehb.md, results_benchmark\posthoc_step.md
pause
exit /b 0
:fail
echo A step failed. Check the newest .log file, then run this file again.
pause
exit /b 1
