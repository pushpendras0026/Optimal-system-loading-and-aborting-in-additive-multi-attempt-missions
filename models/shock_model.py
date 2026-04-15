"""
Shock survival model — Equations 3, 4, 5 of the paper.
here we have implemented the below funciton 
q(h, Gamma, gamma_)
    Conditional survival probability upon the h-th shock (Eq 3).
Q(H, Gamma, gamma_)
    Cumulative survival probability through H shocks (Eq 4).
P(t, i, rho)
    Poisson PMF — probability of exactly i shocks in time t (Eq 5).
"""

import math
from functools import lru_cache

@lru_cache(None)                          
def q(h, Gamma, gamma_):
    """
    Conditional survival probability upon the h-th shock (Eq 3) given prev are survived .
    q(0) ≡ 1
    q(h) = Γ · γ^(h-1)   for h ≥ 1
    Parameters
    ----------
    h : int
        Shock index (0-based).
    Gamma : float
        Shock resistance factor Γ (survival prob on first shock).
    gamma_ : float 
        Shock resistance deterioration factor γ (0 < γ < 1).

    Returns
    -------
    float
        Conditional survival probability.
    """
    if h == 0:
        return 1.0
    return Gamma * (gamma_ ** (h - 1))


@lru_cache(None)
def Q(H, Gamma, gamma_):
    """
    Cumulative survival probability through H shocks (Eq 4).

    Q(H) = ∏_{j=0}^{H} q(j) = Γ^H · γ^{H(H-1)/2}

    Parameters
    ----------
    H : int
        Total number of shocks experienced.
    Gamma : float
        Shock resistance factor Γ.
    gamma_ : float
        Shock resistance deterioration factor γ.

    Returns
    -------
    float
        Probability of surviving all H shocks.
    """
    if H == 0:
        return 1.0
    return (Gamma ** H) * (gamma_ ** (H * (H - 1) / 2))


def P(t, i, rho):
    """
    Poisson probability mass function (Eq 5).

    P(t, i, ρ) = (ρt)^i / i! · exp(-ρt)

    Probability of exactly i events (shocks) in time interval t
    when the arrival rate is ρ.

    Parameters
    ----------
    t : float
        Time duration.
    i : int
        Number of events (shocks).
    rho : float
        Arrival rate (HPP rate).

    Returns
    -------
    float
        Probability of exactly i events in time t.
    """
    if t < 0 or i < 0 or rho < 0:
        return 0.0
    if t == 0:
        return 1.0 if i == 0 else 0.0

    rt = rho * t
    # Use log-space computation for numerical stability with large i
    log_prob = i * math.log(rt) - rt - math.lgamma(i + 1)
    return math.exp(log_prob)

