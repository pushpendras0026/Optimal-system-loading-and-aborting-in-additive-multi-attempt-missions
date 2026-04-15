"""
Unit tests for the shock model (Eqs 3-5).
Tests q(h), Q(H), and P(t, i, rho) against known analytical values.
"""

import sys
import os
import math

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.shock_model import q, Q, P


def test_q_h():
    """Test conditional survival probability q(h) — Eq 3."""
    Gamma = 0.93
    gamma_ = 0.99

    # q(0) = 1 always
    assert q(0, Gamma, gamma_) == 1.0, "q(0) must be 1"

    # q(1) = Gamma * gamma^0 = Gamma
    assert abs(q(1, Gamma, gamma_) - 0.93) < 1e-10, f"q(1) = {q(1, Gamma, gamma_)}"

    # q(2) = Gamma * gamma^1 = 0.93 * 0.99 = 0.9207
    assert abs(q(2, Gamma, gamma_) - 0.9207) < 1e-10, f"q(2) = {q(2, Gamma, gamma_)}"

    # q(3) = Gamma * gamma^2 = 0.93 * 0.9801 = 0.911493
    expected = 0.93 * 0.99**2
    assert abs(q(3, Gamma, gamma_) - expected) < 1e-10, f"q(3) = {q(3, Gamma, gamma_)}"

    print("  [PASS] q(h) — Eq 3")


def test_Q_H():
    """Test cumulative survival probability Q(H) — Eq 4."""
    Gamma = 0.93
    gamma_ = 0.99

    # Q(0) = 1
    assert Q(0, Gamma, gamma_) == 1.0, "Q(0) must be 1"

    # Q(1) = Gamma^1 * gamma^0 = 0.93
    assert abs(Q(1, Gamma, gamma_) - 0.93) < 1e-10, f"Q(1) = {Q(1, Gamma, gamma_)}"

    # Q(2) = Gamma^2 * gamma^(2*1/2) = 0.8649 * 0.99 = 0.856251
    expected = 0.93**2 * 0.99**(2*1/2)
    assert abs(Q(2, Gamma, gamma_) - expected) < 1e-10, f"Q(2) = {Q(2, Gamma, gamma_)}"

    # Q(3) = Gamma^3 * gamma^(3*2/2) = 0.804357 * 0.9801 = 0.788350
    expected = 0.93**3 * 0.99**(3*2/2)
    assert abs(Q(3, Gamma, gamma_) - expected) < 1e-10, f"Q(3) = {Q(3, Gamma, gamma_)}"

    # Verify Q(H) = product(q(j) for j=0..H)
    for H in range(10):
        product = 1.0
        for j in range(H + 1):
            product *= q(j, Gamma, gamma_)
        assert abs(Q(H, Gamma, gamma_) - product) < 1e-10, \
            f"Q({H}) product check failed"

    print("  [PASS] Q(H) — Eq 4")


def test_P_poisson():
    """Test Poisson PMF P(t, i, rho) — Eq 5."""
    # P(t, 0, rho) = exp(-rho*t)
    assert abs(P(1.0, 0, 1.0) - math.exp(-1.0)) < 1e-10

    # P(t, 1, rho) = rho*t * exp(-rho*t)
    assert abs(P(1.0, 1, 1.0) - math.exp(-1.0)) < 1e-10

    # P(0, 0, rho) = 1.0
    assert P(0, 0, 1.0) == 1.0

    # P(0, i>0, rho) = 0.0
    assert P(0, 1, 1.0) == 0.0

    # Sum of PMF should be ~1
    total = sum(P(5.0, i, 0.65) for i in range(50))
    assert abs(total - 1.0) < 1e-8, f"PMF sum = {total}"

    print("  [PASS] P(t, i, rho) — Eq 5")


def run_all():
    print("Testing Shock Model (Eqs 3-5):")
    test_q_h()
    test_Q_H()
    test_P_poisson()
    print("  All shock model tests PASSED!\n")


if __name__ == '__main__':
    run_all()
