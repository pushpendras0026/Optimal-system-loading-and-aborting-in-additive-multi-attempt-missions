"""
Run all tests in the testing suite.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from testing.test_shock_model import run_all as run_shock
from testing.test_outcomes import run_all as run_outcomes
from testing.test_eml import run_all as run_eml


def main():
    print("=" * 60)
    print("RUNNING ALL TESTS")
    print("=" * 60)
    print()

    t0 = time.time()

    run_shock()
    run_outcomes()
    run_eml()

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"All tests completed in {elapsed:.1f}s")
    print("=" * 60)


if __name__ == '__main__':
    main()
