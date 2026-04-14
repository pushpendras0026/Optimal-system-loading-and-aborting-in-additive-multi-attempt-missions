# Optimal System Loading and Aborting in Additive Multi-Attempt Missions

This repository contains the optimization logic and experimental codebase used to generate analytical metrics, tables, and figures from the research paper. The computationally demanding Genetic Algorithm (GA) has been thoroughly optimized and stabilized to take advantage of multi-threaded processors.

---

## Getting Started

To ensure maximum stability and exact reproduction of the environments used here, we use a Python Virtual Environment (`venv`). 

### 1. Setup the Virtual Environment
First, clone the repository. Then, open your terminal (or Command Prompt) inside the project folder and run:
**(Windows)**
```bash
python -m venv venv
venv\Scripts\activate
```
**(Mac/Linux)**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Exact Dependencies
Once your environment is activated (`(venv)` should show up on your terminal next to the path), install the frozen package dependencies:
```bash
pip install -r requirements.txt
```

---

## How to run the Experiments (`experiments.py`)

Due to the heavy computational load of the Genetic Algorithm, generating all permutations at once requires significant CPU power. There are two primary ways to run the experiments depending on your preference. All generated tables (`.txt` files) and figures (`.png` files) will be saved automatically into the `output/` folder.

### Option 1: Run in Chunks (Recommended for Stability)
We have provided a Windows batch script named `run_chunks.bat` which will automatically break down the execution into 5 smaller sequential chunks. It forces the use of 20 CPU threads (`--workers 20`) to heavily speed up execution on multi-core workstations.

To use this method:
1. Ensure your Virtual Environment is activated.
2. Double-click on `run_chunks.bat` from your File Explorer, or simply run `run_chunks` in your terminal.
3. Let it execute sequentially. It will notify you as it finishes each part (1/5 ... 5/5). 
4. If any step fails, the script will gracefully pause without losing your previous progress.

### Option 2: Run All Manually from Terminal
You can manually run the python script from your activated terminal. To run absolutely everything at once while fully utilizing a powerful CPU:
```bash
python experiments.py --all --workers 20
```
*(If you have a CPU with a different number of threads, adjust the `--workers` flag accordingly).*

If you ever wish to generate only specific plots or tables individually, you can use targeted flags:
* `python experiments.py --fig5` (For Figures 4 & 5)
* `python experiments.py --fig6 --workers 20` (For Tables 3, 4, 5 and Figure 6)
* `python experiments.py --fig7 --workers 20` (For Figure 7)
* `python experiments.py --fig8 --workers 20` (For Tables 6, 7, 8 and Figure 8)
* `python experiments.py --fig9 --workers 20` (For Figure 9)

### Tuning the Algorithm
The Genetic Algorithm (GA) parameters can be fine-tuned with `--maxiter N` or `--popsize N` during any of the Python commands to control the trade-off between calculation speed and optimization precision.
