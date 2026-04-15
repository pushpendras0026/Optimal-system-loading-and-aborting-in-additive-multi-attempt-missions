"""
Analytical EML evaluation engine — Equations 12–22 and Section 3.4 pseudo-code.

This module implements the UGF-based recursive EML computation algorithm.
The UGF is represented as a dictionary {work_amount: probability}.
Functions
---------
pi_filter(ugf, W)
    Filter operator π — removes terms where g ≥ W (Eq 14).
ugf_update(ugf_filtered, d_k, v_k, w_n)
    UGF recursion — computes u_k from π(u_{k-1}) (Eq 15).
chi(ugf_filtered, f_k, a_k, d_k, v_k, w_n, n, cfg)
    EML contribution for attempt k < K (Eq 18).
psi(ugf_filtered, f_k, a_k, d_k, v_k, w_n, n, cfg)
    EML contribution for the last attempt k = K (Eq 21).
compute_eml(malp, cfg)
    Compute total EML for a given MALP (Eq 22, Section 3.4 algorithm).
"""

from models.outcomes import compute_all_outcomes

def pi_filter(ugf, W):
    """
    Filter operator π (Eq 14).

    π(u_{k-1}(z)) = Σ 1(g_{k-1,i} < W) · p_{k-1,i} · z^{g_{k-1,i}}

    Removes terms from the UGF where the accumulated work g ≥ W,
    since those states mean the mission is already completed and
    no further attempt is needed.

    Parameters
    ----------
    ugf : dict
        {work_amount: probability} representing u_{k-1}(z).
    W : float
        Required mission work.

    Returns
    -------
    dict
        Filtered UGF containing only terms with g < W.
    """
    return {g: p for g, p in ugf.items() if g < W}


def ugf_update(ugf_filtered, d_k, v_k, w_n):
    """
    UGF recursion (Eq 15).
    u_k(z) = π(u_{k-1}(z)) ⊗ Ω_k(z)
    where Ω_k(z) = d_k · z^{w(n_k)} + v_k · z^0
    For each state g in the filtered UGF:
    - With probability d_k: work increases by w(n_k) → new state g + w(n_k)
    - With probability v_k: work stays at g → new state g

    Parameters
    ----------
    ugf_filtered : dict
        Filtered UGF π(u_{k-1}(z)).
    d_k : float
        Delivery success probability for attempt k.
    v_k : float
        Abort survival probability for attempt k and system surviive abort and complete RA .
    w_n : float
        Work amount w(n_k) for loading level n_k.

    Returns
    -------
    dict
        Updated UGF u_k(z).
    """
    new_ugf = {}
    for g, p in ugf_filtered.items():
        # Delivery success: work increases by w(n_k)
        g_new = g + w_n
        # Term 1: p_{k-1, j} * d_k * z^{g + w(n_k)}
        new_ugf[g_new] = new_ugf.get(g_new, 0.0) + p * d_k

        # Abort survival: work stays at g
        # Term 2: p_{k-1, j} * v_k * z^{g + 0}
        new_ugf[g] = new_ugf.get(g, 0.0) + p * v_k

    return new_ugf


def chi(ugf_filtered, f_k, a_k, d_k, v_k, w_n, n, cfg):
    """
    EML contribution for attempt k < K (Eq 18).
    E_k = χ(π(u_{k-1}(z)), m_k, ξ_k, n_k)
        = Σ_{j=0}^{J} p_{k-1,j} {
            f_k · [(W - g_{k-1,j}) · C_U + c(n_k)]
          + a_k · [max(0, W - g_{k-1,j} - w(n_k)) · C_U + σ(n_k)]
          }

    For k < K, the surviving outcomes (d+v) only contribute the
    attempt cost c(n_k) — no work penalty since the mission continues.
    as in other cases the expected loss are 0 
    Parameters
    ----------
    ugf_filtered : dict
        Filtered UGF π(u_{k-1}(z)).
    f_k, a_k, d_k, v_k : float
        Single-attempt outcome probabilities.
    w_n : float
        Work amount w(n_k).
    n : int
        Loading level n_k.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    float
        EML contribution from attempt k.
    """
    W = cfg['W']
    C_U = cfg['C_U']
    c_n = cfg['c'][n]
    sigma_n = cfg['sigma']  # σ(n_k) = C_AV = 20 for all n

    E_k = 0.0
    for g, p in ugf_filtered.items():
        # System loss during attempt (f): uncompleted work penalty + system cost
        loss_f = f_k * ((W - g) * C_U + c_n)

        # System loss during RP after successful OP (a): partial work done
        remaining_after_op = max(0, W - g - w_n)
        loss_a = a_k * (remaining_after_op * C_U + sigma_n)

        E_k += p * (loss_f + loss_a)

    return E_k


def psi(ugf_filtered, f_k, a_k, d_k, v_k, w_n, n, cfg):
    """
    EML contribution for the last attempt k = K (Eq 21).

    E_K = ψ(π(u_{K-1}(z)), m_K, ξ_K, n_K)
        = Σ_{j} p_{K-1,j} {
            f_K · [(W - g_j) · C_U + c(n_K)]
          + a_K · [max(0, W - g_j - w(n_K)) · C_U + σ(n_K)]
          + v_K · (W - g_j) · C_U
          + d_K · (W - g_j - w(n_K)) · C_U
          }

    For k = K, surviving outcomes also incur work penalties since
    there are no further attempts.

    Parameters
    ----------
    ugf_filtered : dict
        Filtered UGF π(u_{K-1}(z)).
    f_k, a_k, d_k, v_k : float
        Single-attempt outcome probabilities.
    w_n : float
        Work amount w(n_K).
    n : int
        Loading level n_K.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    float
        EML contribution from the final attempt K.
    """
    W = cfg['W']
    C_U = cfg['C_U']
    c_n = cfg['c'][n]
    sigma_n = cfg['sigma']

    E_K = 0.0
    for g, p in ugf_filtered.items():
        # System loss (f): uncompleted work penalty + system cost
        loss_f = f_k * ((W - g) * C_U + c_n)

        # RP loss after OP success (a): partial completion + system cost
        remaining_after_op = max(0, W - g - w_n)
        loss_a = a_k * (remaining_after_op * C_U + sigma_n)

        # Abort survival in last attempt (v): mission terminates, work penalty
        loss_v = v_k * (W - g) * C_U

        # Delivery success in last attempt (d): partial completion penalty
        loss_d = d_k * (W - g - w_n) * C_U

        E_K += p * (loss_f + loss_a + loss_v + loss_d)

    return E_K


def compute_eml(malp, cfg):
    """
    Compute total EML for a given MALP — Section 3.4 Algorithm & Eq 22.

    E(m, ξ, n) = Σ_{k=1}^{K} E_k(m, ξ, n)

    Algorithm (Section 3.4 pseudo-code):
      1. Initialize E = 0, u_0(z) = z^0
      2. For k = 1 to K:
         a. Calculate d_k, a_k, v_k, f_k (Eqs 7-11)
         b. Apply filter π to u_{k-1}(z) (Eq 14)
         c. If k < K: E += χ(π(u_{k-1}), ...) (Eq 18)
            If k = K: E += ψ(π(u_{K-1}), ...) (Eq 21)
         d. Update u_k(z) (Eq 15)
      3. Return E

    Parameters
    ----------
    malp : list of tuples
        [(m_1, xi_1, n_1), (m_2, xi_2, n_2), ..., (m_K, xi_K, n_K)]
        Each tuple specifies the shock threshold, time threshold,
        and loading level for attempt k.
    cfg : dict
        Configuration dictionary from config.get_config().

    Returns
    -------
    float
        Total expected mission loss E.
    """
    K = len(malp)
    W = cfg['W']

    # Step 1: Initialize
    E = 0.0
    ugf = {0: 1.0}  # u_0(z) = z^0 (zero work done, probability 1)

    # Step 2: Loop over attempts
    for k in range(1, K + 1):
        m_k, xi_k, n_k = malp[k - 1]

        # Apply structural fatigue (wear and tear) to Gamma across attempts
        cfg_k = cfg.copy()
        if 'wear_factor' in cfg_k:
            cfg_k['Gamma'] = cfg_k['Gamma'] * (cfg_k['wear_factor'] ** (k - 1))

        # Step 2a: Compute single-attempt outcome probabilities
        outcomes = compute_all_outcomes(m_k, xi_k, n_k, cfg_k)
        d_k = outcomes['d']
        a_k = outcomes['a']
        v_k = outcomes['v']
        f_k = outcomes['f']
        w_n = cfg['w'][n_k]

        # Step 2b: Apply filter π
        ugf_f = pi_filter(ugf, W)

        # If no states remain (all work completed), no more contributions
        if not ugf_f:
            break
        # Step 2c: Compute EML contribution
        if k < K:
            E += chi(ugf_f, f_k, a_k, d_k, v_k, w_n, n_k, cfg_k)
        else:
            E += psi(ugf_f, f_k, a_k, d_k, v_k, w_n, n_k, cfg_k)
        # Step 2d: Update UGF for next iteration
        ugf = ugf_update(ugf_f, d_k, v_k, w_n)

    return E
