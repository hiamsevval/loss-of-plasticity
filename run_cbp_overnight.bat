
@echo off

cd /d "%~dp0"

echo ========================================
echo Overnight Continual Backpropagation
echo 150 tasks - 3 independent seeds
echo ========================================

for %%s in (42 43 44) do (
    echo.
    echo Starting CBP seed %%s

    python -u -m experiments.run_cbp ^
        --num-tasks 150 ^
        --samples-per-task 60000 ^
        --hidden-size 2000 ^
        --num-hidden-layers 3 ^
        --learning-rate 0.003 ^
        --batch-size 1 ^
        --replacement-rate 1e-6 ^
        --decay-rate 0.99 ^
        --maturity-threshold 100 ^
        --seed %%s ^
        --device cuda

    if errorlevel 1 (
        echo Experiment failed at seed %%s
        exit /b 1
    )

    echo Seed %%s completed successfully.
)

echo.
echo ========================================
echo All three CBP experiments completed.
echo ========================================
