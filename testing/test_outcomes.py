"""
Unit tests for single-attempt outcome probabilities (Eqs 7-11).
Tests s, d, a, v, f for probability consistency and boundary conditions.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from models.outcomes import compute_all_outcomes, s, d, v, f


def test_probability_consistency():
    """Test that s + v + f = 1 and d + a = s for various parameters."""
    cfg = get_config()

    test_cases = [
        (1, 0.1, 1),
        (3, 5.0, 1),
        (5, 8.0, 2),
        (10, 15.0, 3),
        (6, 20.0, 4),
    ]

    for m, xi, n in test_cases:
        out = compute_all_outcomes(m, xi, n, cfg)

        # s + v + f = 1
        total = out['s'] + out['v'] + out['f']
        assert abs(total - 1.0) < 1e-6, \
            f"s+v+f={total} for (m={m}, xi={xi}, n={n})"

        # d + a = s
        da = out['d'] + out['a']
        assert abs(da - out['s']) < 1e-6, \
            f"d+a={da} != s={out['s']} for (m={m}, xi={xi}, n={n})"

        # All probabilities non-negative
        for key in ['s', 'd', 'a', 'v', 'f']:
            assert out[key] >= -1e-10, \
                f"{key}={out[key]} < 0 for (m={m}, xi={xi}, n={n})"

    print("  [PASS] Probability consistency (s+v+f=1, d+a=s)")


def test_boundary_conditions():
    """Test boundary behaviors."""
    cfg = get_config()

    # With very large m (never abort) and large xi, s should be high
    out_large = compute_all_outcomes(100, 100.0, 1, cfg)
    assert out_large['v'] < 0.01, \
        f"v should be ~0 for large m, got {out_large['v']}"

    # With m=1, xi near 0, v should be ~0 (no time to abort)
    out_tiny_xi = compute_all_outcomes(1, 0.001, 1, cfg)
    assert out_tiny_xi['v'] < 0.01, \
        f"v should be ~0 for tiny xi, got {out_tiny_xi['v']}"

    print("  [PASS] Boundary conditions")


def test_loading_level_effect():
    """Higher loading levels should have different risk profiles."""
    cfg = get_config()

    out1 = compute_all_outcomes(3, 5.0, 1, cfg)
    out4 = compute_all_outcomes(3, 5.0, 4, cfg)

    # Higher loading = higher shock rate = lower survival
    assert out4['f'] > out1['f'], \
        f"n=4 should have higher f than n=1 ({out4['f']} vs {out1['f']})"

    print("  [PASS] Loading level effect")


def run_all():
    print("Testing Outcome Probabilities (Eqs 7-11):")
    test_probability_consistency()
    test_boundary_conditions()
    test_loading_level_effect()
    print("  All outcome tests PASSED!\n")


if __name__ == '__main__':
    run_all()
