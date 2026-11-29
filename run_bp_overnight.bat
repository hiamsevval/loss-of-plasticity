
@echo off

cd /d "%~dp0"

echo ========================================
echo Overnight Standard Backpropagation
echo 150 tasks - 3 independent seeds
echo ========================================

for %%s in (42 43 44) do (
    echo.
    echo Starting seed %%s

    python -u -m experiments.run_backprop ^
        --num-tasks 150 ^
        --samples-per-task 60000 ^
        --hidden-size 2000 ^
        --num-hidden-layers 3 ^
        --learning-rate 0.003 ^
        --batch-size 1 ^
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
echo All three experiments completed.
echo ========================================
