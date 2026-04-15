"""
Single-attempt outcome probabilities — Equations 7, 8, 9, 10, 11.

Functions
---------
s(m, xi, n, cfg)
    OP survival probability (Eq 7).
d(m, xi, n, cfg)
    Delivery success probability (Eq 8).
a(m, xi, n, cfg)
    RP loss probability (Eq 9) = s - d.
v(m, xi, n, cfg)
    Abort survival probability (Eq 10).
f(m, xi, n, cfg)
    System loss probability (Eq 11) = 1 - s - v.
compute_all_outcomes(m, xi, n, cfg)
    Compute all five probabilities at once.
"""

from scipy.integrate import quad
from models.shock_model import P, Q


def _truncation_limit(cfg):
    """Return the upper truncation limit J for sums."""
    return cfg['J']

def s(m, xi, n, cfg):
    """
    OP survival probability (Eq 7).

    s(m_k, ξ_k, n_k) = Σ_{i=0}^{m-1} P(ξ, i, Λ(n, beta=cfg.get('beta', 1.0)))
                        · Σ_{j=0}^{J} P(τ(n)-ξ, j, Λ(n, beta=cfg.get('beta', 1.0))) · Q(i+j)
    J was actually inf but we have capped it down J 
    
    The system survives the OP if it receives fewer than m shocks
    before time ξ (no abort triggered) and then survives to the end
    of the OP at time τ(n).

    Parameters
    ----------
    m : int
        Shock number threshold for aborting.
    xi : float
        Time threshold for aborting (ξ_k).
    n : int
        Loading level (1..4).
    cfg : dict
        Configuration dictionary from config.get_config().

    Returns
    -------
    float
        Probability of surviving the entire OP.
    """
    tau_n = cfg['tau'][n]
    Lambda_n = cfg['Lambda'][n]
    Gamma_ = cfg['Gamma']
    gamma_ = cfg['gamma_']
    J_max = _truncation_limit(cfg)

    result = 0.0
    for i in range(m):  # i = 0, 1, ..., m-1
        p_xi = P(xi, i, Lambda_n, beta=cfg.get('beta', 1.0))
        if p_xi < 1e-300:
            continue
        inner_sum = 0.0
        for j in range(J_max + 1):
            p_tau = P(tau_n - xi, j, Lambda_n, beta=cfg.get('beta', 1.0))
            if p_tau < 1e-300:
                continue
            inner_sum += p_tau * Q(i + j, Gamma_, gamma_)
        result += p_xi * inner_sum

    return result


def d(m, xi, n, cfg):
    """
    Delivery success probability (Eq 8).

    d(m_k, ξ_k, n_k) = Σ_{i=0}^{m-1} P(ξ, i, Λ(n, beta=cfg.get('beta', 1.0)))
                        · Σ_{j=0}^{J} P(τ(n)-ξ, j, Λ(n, beta=cfg.get('beta', 1.0)))
                        · Σ_{h=0}^{J} P(θ, h, μ, beta=cfg.get('beta', 1.0)) · Q(i+j+h)

    The system survives the OP AND the subsequent RP (return phase).

    Parameters
    ----------
    m : int
        Shock number threshold for aborting.
    xi : float
        Time threshold for aborting.
    n : int
        Loading level (1..4).
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    float
        Probability of successful delivery (OP + RP survival).
    """
    tau_n = cfg['tau'][n]
    Lambda_n = cfg['Lambda'][n]
    theta_ = cfg['theta']
    mu_ = cfg['mu']
    Gamma_ = cfg['Gamma']
    gamma_ = cfg['gamma_']
    J_max = _truncation_limit(cfg)

    result = 0.0
    for i in range(m):  # i = 0, ..., m-1
        p_xi = P(xi, i, Lambda_n, beta=cfg.get('beta', 1.0))
        if p_xi < 1e-300:
            continue
        for j in range(J_max + 1):
            p_tau = P(tau_n - xi, j, Lambda_n, beta=cfg.get('beta', 1.0))
            if p_tau < 1e-300:
                continue
            # RP survival sum
            rp_sum = 0.0
            for h in range(J_max + 1):
                p_theta = P(theta_, h, mu_, beta=cfg.get('beta', 1.0))
                if p_theta < 1e-300:
                    continue
                rp_sum += p_theta * Q(i + j + h, Gamma_, gamma_)
            result += p_xi * p_tau * rp_sum

    return result


def a(m, xi, n, cfg):
    """
    RP loss probability (Eq 9).

    a(m_k, ξ_k, n_k) = s(m_k, ξ_k, n_k) - d(m_k, ξ_k, n_k)

    The system survives the OP but is lost during the RP.

    Parameters
    ----------
    m, xi, n, cfg : as above.

    Returns
    -------
    float
        Probability of system loss during RP.
    """
    return s(m, xi, n, cfg) - d(m, xi, n, cfg)


def v(m, xi, n, cfg):
    """
    Abort survival probability (Eq 10).

    v(m_k, ξ_k, n_k) = ∫_0^{ξ_k} P(t, m-1, Λ(n, beta=cfg.get('beta', 1.0))) · Λ(n)
                        · Σ_{h=0}^{J} P(φ(t, n), h, μ(n, beta=cfg.get('beta', 1.0))) · Q(m+h) dt

    The OP is aborted at the m-th shock (before time ξ), and the
    system survives the subsequent RA (rescue action / abort return).

    Parameters
    ----------
    m, xi, n, cfg : as above.

    Returns
    -------
    float
        Probability of aborting and surviving the RA.
    """
    Lambda_n = cfg['Lambda'][n]
    lam_n = cfg['lam'][n]
    phi_r = cfg['phi_ratio'][n]
    Gamma_ = cfg['Gamma']
    gamma_ = cfg['gamma_']
    J_max = _truncation_limit(cfg)

    if xi <= 0 or m < 1:
        return 0.0

    def integrand(t):
        # P(t, m-1, Λ(n, beta=cfg.get('beta', 1.0))) · Λ(n)  — the m-th shock arrives exactly at time t
        p_val = P(t, m - 1, Lambda_n, beta=cfg.get('beta', 1.0)) * Lambda_n

        if p_val < 1e-300:
            return 0.0

        # RA duration: φ(t, n) = phi_ratio[n] * t
        phi_t = phi_r * t

        # Sum over RA shocks
        ra_sum = 0.0
        for h in range(J_max + 1):
            p_phi = P(phi_t, h, lam_n, beta=cfg.get('beta', 1.0))
            if p_phi < 1e-300:
                continue
            ra_sum += p_phi * Q(m + h, Gamma_, gamma_)

        return p_val * ra_sum

    result, _ = quad(integrand, 0, xi, limit=100, epsabs=1e-12, epsrel=1e-10)
    return result


def f(m, xi, n, cfg):
    """
    System loss probability (Eq 11).

    f(m_k, ξ_k, n_k) = 1 - s(m_k, ξ_k, n_k) - v(m_k, ξ_k, n_k)

    The system is lost during the attempt (either during OP before
    abort, or during RA after abort).

    Parameters
    ----------
    m, xi, n, cfg : as above.

    Returns
    -------
    float
        Probability of system loss in this attempt.
    """
    return 1.0 - s(m, xi, n, cfg) - v(m, xi, n, cfg)


def compute_all_outcomes(m, xi, n, cfg):
    """
    Compute all five single-attempt outcome probabilities.

    Returns
    -------
    dict
        {'s': ..., 'd': ..., 'a': ..., 'v': ..., 'f': ...}
        All probabilities for the given (m, ξ, n).
    """
    s_val = s(m, xi, n, cfg)
    d_val = d(m, xi, n, cfg)
    a_val = s_val - d_val       # Eq 9
    v_val = v(m, xi, n, cfg)
    f_val = 1.0 - s_val - v_val  # Eq 11

    return {
        's': s_val,
        'd': d_val,
        'a': a_val,
        'v': v_val,
        'f': f_val,
    }
