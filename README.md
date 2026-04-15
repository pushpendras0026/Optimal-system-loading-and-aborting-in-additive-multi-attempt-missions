# Optimal System Loading and Aborting in Additive Multi-Attempt Missions

[![Python 3.x](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/) 

This repository contains the numerical implementation, mathematical optimization, and extended research simulation for the paper **"Optimal System Loading and Aborting in Additive Multi-Attempt Missions"** (Levitin, Xing, and Dai).

We implemented the analytical models and built a multi-threaded Genetic Algorithm (GA) framework to find the theoretical optimal limits of missions involving autonomous aerial vehicles under severe environmental hazards, minimizing Expected Mission Loss (EML).

---

## The Problem (Summary)

The optimization tasks revolve around a fleet of autonomous vehicles attempting to deliver total required work ($W$) across a maximum number of attempts ($K$). The mission takes place in an environment where shocks occur under a Poisson process.

**The algorithm optimizes the decision policy across two variables per attempt:**
1. **Loading Level:** Determines how much payload the vehicle carries. Higher capacity provides higher throughput but slows the vehicle operation phase, increasing the probability of incurring shocks.
2. **Abort Thresholds:** Defines a strict policy on when to immediately abort the ongoing attempt (based on shocks sustained $m$ and time passed $\xi$) to preserve the vehicle for future attempts.

The repository constructs Universal Generating Function (UGF) probability matrices evaluated natively via Differential Evolution to output the strict mathematical optimum.

---

## Project Structure

* **`models/`**: Houses the strict mathematical models representing single-attempt outcome probabilities and the core Poisson Shock equations. 
* **`engines/`**: The main analytical engine. Implements the UGF equations to track probabilities recursively across attempts recursively.
* **`optimizer.py`**: Contains the Genetic Algorithm logic minimizing EML.
* **`testing/`**: Complete Unit-Test suite ensuring the underlying mathematical framework operates exactly according to theoretical bounds.
* **`added_features/`**: **Research Extension Module**. A standalone environment modifying the mathematical scope to simulate Non-Homogeneous Poisson Weibull variables (accelerating hazard conditions) and Structural Fatigue degradation across consecutive deployments.

---

## Installation & Environment Setup

It is strongly advised to utilize a Virtual Environment to map dependencies consistently to the provided constraints.

### 1. Clone & Activate
**On Windows:**
```powershell
git clone https://github.com/yourusername/OPTI_PROJECT.git
cd OPTI_PROJECT
python -m venv venv
venv\Scripts\activate
```
**On macOS/Linux:**
```bash
git clone https://github.com/yourusername/OPTI_PROJECT.git
cd OPTI_PROJECT
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Install the frozen package array:
```bash
pip install -r requirements.txt
```

---

## Running the Experiments

Because the GA maps comprehensive configuration permutations, generating outputs is computationally intensive. The scripts default to multi-threading (`--workers 20`) to map evenly across typical modern CPUs.

Automated shell scripts are provided to properly queue the chunks. All terminal execution graphs and result matrices are routed entirely into the dynamically generated `output/` directory.

### Option 1: Automated Execution Scripts (Recommended)
This runs the full suite sequentially, avoiding memory bottlenecks.

1. **On Windows:** Double-click `run_chunks.bat` from File Explorer. 
2. **On macOS/Linux:** Authorize the script via `chmod +x run_chunks.command`, then execute `./run_chunks.command` via Terminal or double-click.

### Option 2: Manual Terminal Execution 
You can isolate individual functions or force the entire workload via manual commands:

```bash
# Force sequential complete evaluation
python experiments.py --all --workers 20

# Execute strictly defined outputs
python experiments.py --fig5                            # Figures 4 & 5
python experiments.py --fig6 --workers 20               # Tables 3, 4, 5 and Figure 6
python experiments.py --fig7 --workers 20               # Figure 7
python experiments.py --fig8 --workers 20               # Tables 6, 7, 8 and Figure 8
python experiments.py --fig9 --workers 20               # Figure 9
```
*Note: The `--workers` flag can be adjusted to match your hardware's actual logical core count.*

---

## The `added_features/` Research Extension

This repository integrates a standalone extension evaluating advanced physical bounds, deliberately placed within the `added_features/` directory to preserve the base academic implementations. Rather than assuming static operational conditions, this module formulates optimal mission behavior under two dynamically compounding variables:

### 1. Non-Homogeneous Hazards (Weather Worsening)
The core paper calculates hazard arrivals using a standard Homogeneous Poisson Process (HPP), enforcing a strict constant rate where expected shocks scale linearly ($R = \rho t$). In operational reality—such as advancing into tracking defenses or intensifying storm structures—environmental hostility surges relative to exposure time.

This extension modifies shock equations according to a **Non-Homogeneous Poisson Process (NHPP)** governed by a Weibull intensity scale. The cumulative shock function dynamically shifts to $R = \rho t^\beta$. Using an incorporated configurable limit $\beta > 1$ (modeled around $\beta = 1.2$), the risk of absorbing catastrophic shocks exponentially accelerates across the mission operational block $\xi$.

### 2. Structural Fatigue (Cumulative Wear-and-Tear)
The initial mathematical formulation operates under the assumption of "perfect repair" between abort windows, immediately restoring intrinsic shock resistance $\Gamma_{0}$ prior to subsequent launches. The extension rejects this to model real-world continuous fatigue. 

It implements an inter-attempt degradation variable (`wear_factor = 0.98`). For each attempt $k$, structural integrity limits are penalized organically via decay factor loops: $\Gamma_k = \Gamma_0 \times \omega^{k-1}$. If a vehicle survives prior sorties to launch on Attempt 4, it is natively more fragile than on Attempt 1. This severely influences the Differential Evolution constraints, mathematically forcing the algorithm away from favoring excessive early-abort strategies by actively taxing mission lifespan limiters.

### Running the Extension
To map trajectories explicitly utilizing the expanded criteria, navigate directly to the targeted directory: 
```bash
cd added_features/
```
The localized runner environments (`run_chunks.bat` and `run_chunks.command`) utilize identical execution parameters as standard evaluations. Experimental datasets mapping theoretical outputs under these fatigue variables will natively route cleanly into `added_features/output/`, safely preserving your base paper evaluation bounds.
