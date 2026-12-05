@echo off
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
set VECLIB_MAXIMUM_THREADS=1

cd /d "%~dp0"

echo ======================================================================
echo Launching ADV-XCMD Cross-Platform Threat Intelligence Dashboard
echo ======================================================================

if exist "dashboard\app.py" (
    streamlit run dashboard\app.py
) else if exist "adv_xcmd\dashboard\app.py" (
    streamlit run adv_xcmd\dashboard\app.py
) else (
    echo Error: Could not locate dashboard\app.py
)

pause