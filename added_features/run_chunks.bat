@echo off
echo ========================================================
echo Running RESEARCH COMBINED FEATURES (Using 20 Workers)
echo [Warning: Output saved to added_features/output/]
echo ========================================================

echo.
echo [1/5] Running Single Attempt Outcomes (Fig 4 and 5)
python experiments.py --fig5
if %ERRORLEVEL% NEQ 0 goto error

echo.
echo [2/5] Running K and CU Sweep (Tables 3-5 and Fig 6)
python experiments.py --fig6 --workers 20
if %ERRORLEVEL% NEQ 0 goto error

echo.
echo [3/5] Running Delivered Weight Distribution (Fig 7)
python experiments.py --fig7 --workers 20
if %ERRORLEVEL% NEQ 0 goto error

echo.
echo [4/5] Running Gamma and W Sweep (Tables 6-8 and Fig 8)
python experiments.py --fig8 --workers 20
if %ERRORLEVEL% NEQ 0 goto error

echo.
echo [5/5] Running Delivered Weight Distribution for Gamma/W (Fig 9)
python experiments.py --fig9 --workers 20
if %ERRORLEVEL% NEQ 0 goto error

echo.
echo ========================================================
echo ALL CHUNKS COMPLETED SUCCESSFULLY! RESULTS IN output/
echo ========================================================
pause
exit /b 0

:error
echo.
echo ========================================================
echo AN ERROR OCCURRED DURING EXECUTION. SCRIPT STOPPED.
echo ========================================================
pause
exit /b 1
