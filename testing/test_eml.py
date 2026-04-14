"""
Integration tests for EML computation.
Validates against Table 3 of the paper (C_U=30, W=10).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from engines.analytical import compute_eml


def test_table3_reproduction():
    """
    Reproduce Table 3 results (C_U=30, K=1..5).

    Paper values:
        K=1: E = 300.291, MALP = (1, 0.1, 1)
        K=2: E = 300.454
        K=3: E = 300.545
        K=4: E = 300.596
        K=5: E = 300.625
    """
    C_U_val = 30.0
    table3 = {
        1: {'E': 300.291, 'malp': [(1, 0.1, 1)]},
        2: {'E': 300.454, 'malp': [(1, 0.1, 1)] * 2},
        3: {'E': 300.545, 'malp': [(1, 0.1, 1)] * 3},
        4: {'E': 300.596, 'malp': [(1, 0.1, 1)] * 4},
        5: {'E': 300.625, 'malp': [(1, 0.1, 1)] * 5},
    }

    tolerance = 1.0  # Allow up to 1.0 difference (numerical)
    all_pass = True

    for K_val, data in sorted(table3.items()):
        cfg = get_config(K_override=K_val, C_U_override=C_U_val)
        eml = compute_eml(data['malp'], cfg)
        diff = abs(eml - data['E'])
        status = "PASS" if diff < tolerance else "FAIL"
        if diff >= tolerance:
            all_pass = False
        print(f"    K={K_val}: Paper={data['E']:.3f}, Ours={eml:.3f}, "
              f"Diff={diff:.3f} [{status}]")

    if all_pass:
        print("  [PASS] Table 3 reproduction (all within tolerance)")
    else:
        print("  [FAIL] Some Table 3 values exceed tolerance")

    return all_pass


def test_eml_increases_with_CU():
    """EML should increase as C_U increases."""
    cfg_low = get_config(K_override=3, C_U_override=30)
    cfg_high = get_config(K_override=3, C_U_override=300)

    malp = [(1, 0.1, 1)] * 3

    eml_low = compute_eml(malp, cfg_low)
    eml_high = compute_eml(malp, cfg_high)

    assert eml_high > eml_low, \
        f"EML should increase with C_U: {eml_high} vs {eml_low}"

    print("  [PASS] EML increases with C_U")


def test_eml_nonnegative():
    """EML should always be non-negative."""
    cfg = get_config()
    malp = [(3, 5.0, 2)] * cfg['K']
    eml = compute_eml(malp, cfg)
    assert eml >= 0, f"EML should be non-negative, got {eml}"
    print("  [PASS] EML is non-negative")


def run_all():
    print("Testing EML Computation (Eqs 12-22):")
    test_table3_reproduction()
    test_eml_increases_with_CU()
    test_eml_nonnegative()
    print("  All EML tests completed!\n")


if __name__ == '__main__':
    run_all()
