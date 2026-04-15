"""
Configuration for "Optimal System Loading and Aborting in Additive Multi-Attempt Missions"
by Levitin, Xing, and Dai.

All parameter names match the paper's notation exactly.
References: Tables 1 and 2 of the paper.
"""


# ============================================================
# Global / Constant Parameters (Table 1)
# ============================================================

W = 10          # Required mission work (default for AV case study)
K = 10          # Maximum number of available attempts (default)
J = 80          # Upper truncation limit for shock-count sums

theta = 8.0     # θ  — RP (return phase) duration
mu = 0.8        # mu -- RP shock rate (HPP rate during return phase)
sigma = 20.0    # σ  — System loss cost (= C_AV, cost of the aerial vehicle)
C_m = 10.0      # C_m — Maintenance / replacement cost per attempt
C_U = 30.0      # C_U — Penalty cost per unit of uncompleted work (varies in experiments)

Gamma = 0.93    # Γ  — Shock resistance factor (survival prob upon first shock)
gamma_ = 0.99   # γ  — Shock resistance deterioration factor (0 < γ < 1)

# ----- RESEARCH EXTENSION CONFIGURATION -----
beta = 1.2          # NHPP Shape factor (1.0 = Normal Flat Hazard; > 1.0 = Hazard Accelerates over time)
wear_factor = 0.98  # Inter-Attempt Fatigue (1.0 = Perfect repair; < 1.0 = Gamma decays over K attempts)
# --------------------------------------------

N_LEVELS = 4    # Number of loading levels available


# ============================================================
# Loading-Level Parameters (Table 2)
# Indexed by loading level n ∈ {1, 2, 3, 4}
# ============================================================

# w(n): Work amount completed in a successful OP with loading level n
w = {1: 1, 2: 2, 3: 6, 4: 10}

# τ(n): Time needed to complete the OP with loading level n
tau = {1: 10, 2: 16, 3: 20, 4: 22}

# φ(t,n)/t: Ratio of RA duration to abort time t
#   RA duration = phi_ratio[n] * t, where t is the time at which abort occurs
phi_ratio = {1: 0.85, 2: 0.87, 3: 0.92, 4: 1.00}

# Λ(n): OP shock rate (HPP rate during operation phase)
Lambda = {1: 0.65, 2: 0.72, 3: 0.85, 4: 0.87}

# λ(n): RA shock rate (HPP rate during rescue/abort return)
lam = {1: 0.65, 2: 0.65, 3: 0.85, 4: 0.90}

# c(n): Cost of system loss during OP or RA
#   c(n) = C_AV + η(n), where η(n) is payload loss cost
c = {1: 22.0, 2: 24.5, 3: 28.0, 4: 31.2}


def get_config(W_override=None, K_override=None, C_U_override=None,
               Gamma_override=None, gamma_override=None):
    """
    Return a configuration dictionary with all paper parameters.
    Allows overriding defaults for sensitivity analysis.

    Returns
    -------
    dict
        Configuration dictionary with all parameters.
    """
    return {
        'W': W_override if W_override is not None else W,
        'K': K_override if K_override is not None else K,
        'J': J,
        'theta': theta,
        'mu': mu,
        'sigma': sigma,
        'C_m': C_m,
        'C_U': C_U_override if C_U_override is not None else C_U,
        'Gamma': Gamma_override if Gamma_override is not None else Gamma,
        'gamma_': gamma_override if gamma_override is not None else gamma_,
        'beta': beta,
        'wear_factor': wear_factor,
        'N_LEVELS': N_LEVELS,
        'w': dict(w),
        'tau': dict(tau),
        'phi_ratio': dict(phi_ratio),
        'Lambda': dict(Lambda),
        'lam': dict(lam),
        'c': dict(c),
    }
