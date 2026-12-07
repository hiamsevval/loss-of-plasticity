
@echo off

cd /d "%~dp0"

echo ========================================
echo Delayed CBP Plasticity Recovery
echo 50 additional tasks - 3 seeds
echo ========================================

for %%s in (42 43 44) do (

    echo.
    echo Continued BP - Seed %%s

    python -u -m experiments.run_delayed_cbp ^
        --method continued_bp ^
        --seed %%s ^
        --additional-tasks 50 ^
        --device cuda

    if errorlevel 1 (
        echo Continued BP failed at seed %%s
        exit /b 1
    )

    echo.
    echo Delayed CBP - Seed %%s

    python -u -m experiments.run_delayed_cbp ^
        --method delayed_cbp ^
        --seed %%s ^
        --additional-tasks 50 ^
        --device cuda

    if errorlevel 1 (
        echo Delayed CBP failed at seed %%s
        exit /b 1
    )
)

echo ========================================
echo All six extension experiments completed.
echo ========================================
