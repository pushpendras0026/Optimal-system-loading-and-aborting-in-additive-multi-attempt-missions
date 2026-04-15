#!/usr/bin/env bash

# This script is the macOS/Linux equivalent to run_chunks.bat
# Make sure to run `chmod +x run_chunks.command` once so you can double-click it on Mac!

# Navigate to the directory where the script is located
cd "$(dirname "$0")"

# Activate the virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

echo "========================================================"
echo "Running Experiments in Smaller Chunks (Using 20 Workers)"
echo "========================================================"

# Function to check for errors
check_error() {
    if [ $? -ne 0 ]; then
        echo ""
        echo "========================================================"
        echo "AN ERROR OCCURRED DURING EXECUTION. SCRIPT STOPPED."
        echo "========================================================"
        exit 1
    fi
}

echo ""
echo "[1/5] Running Single Attempt Outcomes (Fig 4 and 5)"
python3 experiments.py --fig5
check_error

echo ""
echo "[2/5] Running K and CU Sweep (Tables 3-5 and Fig 6)"
python3 experiments.py --fig6 --workers 20
check_error

echo ""
echo "[3/5] Running Delivered Weight Distribution (Fig 7)"
python3 experiments.py --fig7 --workers 20
check_error

echo ""
echo "[4/5] Running Gamma and W Sweep (Tables 6-8 and Fig 8)"
python3 experiments.py --fig8 --workers 20
check_error

echo ""
echo "[5/5] Running Delivered Weight Distribution for Gamma/W (Fig 9)"
python3 experiments.py --fig9 --workers 20
check_error

echo ""
echo "========================================================"
echo "ALL CHUNKS COMPLETED SUCCESSFULLY! RESULTS IN output/"
echo "========================================================"
