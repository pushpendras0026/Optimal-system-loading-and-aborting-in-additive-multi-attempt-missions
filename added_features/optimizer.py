"""
GA Optimizer for MALP — Section 4.3 of the paper.

Paper: "Optimal System Loading and Aborting in Additive Multi-Attempt Missions"
       by Levitin, Xing, and Dai.

The chromosome encodes 3K genes ζ_{k,1..3} ∈ [0, 100], decoded as:
  - m_k  = 1 + 0.1 · ζ_{k,1}         → m_k ∈ [1, 11]
  - ξ_k  = 0.01 · τ(n_k) · ζ_{k,2}   → ξ_k ∈ [0, τ(n_k)]
  - n_k  = 1 + mod(ζ_{k,3}, 4)        → n_k ∈ {1, 2, 3, 4}

Uses scipy.optimize.differential_evolution to minimize EML.
"""

import numpy as np
from scipy.optimize import differential_evolution

from engines.analytical import compute_eml


def decode_chromosome(genes, cfg):
    """
    Decode a flat chromosome array into a MALP.

    Parameters
    ----------
    genes : array-like of floats
        Flat array of 3K values, each in [0, 100].
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    list of tuples
        [(m_1, xi_1, n_1), ..., (m_K, xi_K, n_K)]
    """
    K = cfg['K']
    malp = []
    for k in range(K):
        z1 = genes[3 * k]
        z2 = genes[3 * k + 1]
        z3 = genes[3 * k + 2]

        # Loading level (decoded first since xi depends on tau(n))
        n_k = 1 + int(z3) % cfg['N_LEVELS']

        # Shock threshold
        m_k = int(round(1 + 0.1 * z1))

        # Time threshold
        tau_n = cfg['tau'][n_k]
        xi_k = 0.01 * tau_n * z2

        malp.append((m_k, xi_k, n_k))

    return malp


def encode_malp(malp, cfg):
    """
    Encode a MALP back into a chromosome (approximate inverse of decode).

    Parameters
    ----------
    malp : list of tuples
        [(m_1, xi_1, n_1), ...]
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    list of floats
        Flat chromosome array.
    """
    genes = []
    for m_k, xi_k, n_k in malp:
        z1 = (m_k - 1) / 0.1
        tau_n = cfg['tau'][n_k]
        z2 = xi_k / (0.01 * tau_n) if tau_n > 0 else 0
        z3 = (n_k - 1) % cfg['N_LEVELS']
        genes.extend([z1, z2, z3])
    return genes


def objective(genes, cfg):
    """
    Objective function for the GA: compute EML for decoded MALP.

    Parameters
    ----------
    genes : array-like
        Chromosome (flat array of 3K floats in [0, 100]).
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    float
        EML value (to be minimized).
    """
    malp = decode_chromosome(genes, cfg)
    return compute_eml(malp, cfg)


def optimize_malp(cfg, maxiter=200, popsize=100, seed=42, tol=1e-6,
                  mutation=(0.5, 1.0), recombination=0.8, verbose=True):
    """
    Find the optimal MALP by minimizing EML using differential evolution GA.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    maxiter : int
        Maximum number of generations (default 200).
    popsize : int
        Population size multiplier (default 100).
    seed : int
        Random seed for reproducibility.
    tol : float
        Tolerance for convergence.
    mutation : tuple
        Mutation constant range.
    recombination : float
        Crossover probability.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    dict
        {
            'malp': list of tuples (optimal MALP),
            'eml': float (minimum EML),
            'result': scipy OptimizeResult,
        }
    """
    K = cfg['K']
    n_genes = 3 * K

    # Bounds: each gene ∈ [0, 100]
    bounds = [(0, 100)] * n_genes

    if verbose:
        print(f"Optimizing MALP with K={K}, W={cfg['W']}, C_U={cfg['C_U']}")
        print(f"  GA parameters: popsize={popsize}, maxiter={maxiter}, "
              f"recombination={recombination}")
        print(f"  Search space: {n_genes} genes (3×K)")

    result = differential_evolution(
        objective,
        bounds=bounds,
        args=(cfg,),
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        tol=tol,
        mutation=mutation,
        recombination=recombination,
        polish=True,
        disp=verbose,
    )

    optimal_malp = decode_chromosome(result.x, cfg)

    if verbose:
        print(f"\nOptimal EML = {result.fun:.4f}")
        print("Optimal MALP:")
        for k, (m, xi, n) in enumerate(optimal_malp, 1):
            print(f"  Attempt {k}: m={m}, ξ={xi:.2f}, n={n}")

    return {
        'malp': optimal_malp,
        'eml': result.fun,
        'result': result,
    }


def format_malp(malp):
    """
    Format MALP as a compact string matching paper notation.

    Example: (1,0.1,1)(1,0.1,1)(1,0.1,1)

    Parameters
    ----------
    malp : list of tuples

    Returns
    -------
    str
    """
    parts = []
    for m, xi, n in malp:
        parts.append(f"({m},{xi:.1f},{n})")
    return "".join(parts)
