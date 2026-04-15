"""
This is the Main entry point for the MALP optimization system.

Paper: "Optimal System Loading and Aborting in Additive Multi-Attempt Missions"
       by Levitin, Xing, and Dai.

Usage:
    python main.py --evaluate      Evaluate EML for sample MALPs
    python main.py --optimize      Run GA optimization
    python main.py --reproduce     Reproduce Table 3 results (C_U=30)
    python main.py --sensitivity   Run sensitivity analysis (K, C_U, Gamma, W)
    python main.py --all           Run everything
"""

import argparse
import sys
import time

from config import get_config
from engines.analytical import compute_eml
from optimizer import optimize_malp, format_malp


def evaluate_sample_malps(cfg):
    """Evaluate EML for a set of sample MALPs."""
    print("\n" + "=" * 70)
    print("EML EVALUATION FOR SAMPLE MALPs")
    print("=" * 70)
    print(f"Parameters: W={cfg['W']}, K={cfg['K']}, C_U={cfg['C_U']}, "
          f"Gamma={cfg['Gamma']}, gamma={cfg['gamma_']}")

    K = cfg['K']
    # Sample MALPs to evaluate
    sample_malps = {
        'Conservative (all n=1)': [(1, 0.1, 1)] * K,
        'Moderate (all n=2)':     [(3, 5.0, 2)] * K,
        'Aggressive (all n=4)':   [(6, 15.0, 4)] * K,
        'Mixed (n=3 then n=1)':   [(4, 10.0, 3)] + [(1, 0.1, 1)] * (K - 1),
    }

    print(f"\n{'MALP Policy':<30} {'EML':>12} {'E/C_U':>10}")
    print("-" * 55)

    for name, malp in sample_malps.items():
        eml = compute_eml(malp, cfg)
        print(f"{name:<30} {eml:>12.4f} {eml / cfg['C_U']:>10.4f}")


def reproduce_table3(cfg_base):
    """
    Reproduce Table 3: Best MALP for C_U=30, varying K.

    Paper Table 3 values (C_U=30):
        K=1: E=300.291, MALP=(1,0.1,1)
        K=2: E=300.454, MALP=(1,0.1,1)(1,0.1,1)
        K=3: E=300.545, MALP=(1,0.1,1)(1,0.1,1)(1,0.1,1)
        K=4: E=300.596
        K=5: E=300.625
    """
    print("\n" + "=" * 70)
    print("REPRODUCING TABLE 3: Best MALP solutions for C_U=30")
    print("=" * 70)

    C_U_val = 30.0

    # Table 3 paper MALPs
    table3_malps = {
        1: [(1, 0.1, 1)],
        2: [(1, 0.1, 1), (1, 0.1, 1)],
        3: [(1, 0.1, 1), (1, 0.1, 1), (1, 0.1, 1)],
        4: [(1, 0.1, 1)] * 4,
        5: [(1, 0.1, 1)] * 5,
    }

    table3_E = {1: 300.291, 2: 300.454, 3: 300.545, 4: 300.596, 5: 300.625}

    print(f"\n{'K':>3} {'Paper E':>12} {'Our E':>12} {'Diff':>10} {'MALP'}")
    print("-" * 70)

    for K_val in sorted(table3_malps.keys()):
        cfg = get_config(K_override=K_val, C_U_override=C_U_val)
        malp = table3_malps[K_val]
        eml = compute_eml(malp, cfg)
        paper_eml = table3_E[K_val]
        diff = eml - paper_eml
        malp_str = format_malp(malp)
        print(f"{K_val:>3} {paper_eml:>12.3f} {eml:>12.3f} {diff:>+10.3f}  {malp_str}")


def run_optimization(cfg, maxiter=200, popsize=50):
    """Run GA optimization to find optimal MALP."""
    print("\n" + "=" * 70)
    print("GA OPTIMIZATION")
    print("=" * 70)
    print(f"Parameters: W={cfg['W']}, K={cfg['K']}, C_U={cfg['C_U']}, "
          f"Gamma={cfg['Gamma']}, gamma={cfg['gamma_']}")

    t0 = time.time()
    result = optimize_malp(cfg, maxiter=maxiter, popsize=popsize)
    elapsed = time.time() - t0

    print(f"\nOptimization completed in {elapsed:.1f}s")
    print(f"Optimal EML = {result['eml']:.4f}")
    print(f"Optimal MALP: {format_malp(result['malp'])}")

    return result


def sensitivity_K_CU(cfg_base):
    """
    Section 4.4: Influence of K and C_U.

    Tests different values of K and C_U, evaluating EML for
    a conservative MALP (all n=1, m=1, xi=0.1).
    """
    print("\n" + "=" * 70)
    print("SENSITIVITY: Influence of K and C_U (Section 4.4)")
    print("=" * 70)

    K_values = [1, 2, 3, 5, 7, 10]
    CU_values = [30, 100, 300, 3000]

    # Header
    header = f"{'K':>5}"
    for cu in CU_values:
        header += f" {'C_U=' + str(int(cu)):>14}"
    print(header)
    print("-" * (5 + 15 * len(CU_values)))

    for K_val in K_values:
        row = f"{K_val:>5}"
        for cu in CU_values:
            cfg = get_config(K_override=K_val, C_U_override=cu)
            malp = [(1, 0.1, 1)] * K_val  # Conservative MALP
            eml = compute_eml(malp, cfg)
            row += f" {eml:>14.3f}"
        print(row)


def sensitivity_Gamma_W(cfg_base):
    """
    Section 4.5: Influence of Gamma and W.

    Tests different shock resistance values and mission work requirements.
    """
    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS: Influence of Gamma and W (Section 4.5)")
    print("=" * 70)

    Gamma_values = [0.90, 0.93, 0.95, 0.97, 1.00]
    W_values = [4, 6, 10, 15]

    # Header
    header = f"{'Gamma':>6}"
    for w_val in W_values:
        header += f" {'W=' + str(w_val):>14}"
    print(header)
    print("-" * (6 + 15 * len(W_values)))

    K_val = cfg_base['K']
    for Gamma_val in Gamma_values:
        row = f"{Gamma_val:>6.2f}"
        for w_val in W_values:
            cfg = get_config(W_override=w_val, Gamma_override=Gamma_val)
            malp = [(1, 0.1, 1)] * K_val  # Conservative MALP
            eml = compute_eml(malp, cfg)
            row += f" {eml:>14.3f}"
        print(row)


def main():
    parser = argparse.ArgumentParser(
        description="Optimal MALP for Multi-Attempt Missions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --evaluate        Evaluate sample MALPs
  python main.py --reproduce       Reproduce Table 3 results
  python main.py --optimize        Run GA optimization
  python main.py --sensitivity     Run K/C_U and Gamma/W sensitivity analysis
  python main.py --all             Run everything
        """,
    )
    parser.add_argument('--evaluate', action='store_true',
                        help='Evaluate EML for sample MALPs')
    parser.add_argument('--optimize', action='store_true',
                        help='Run GA optimization')
    parser.add_argument('--reproduce', action='store_true',
                        help='Reproduce Table 3 results (C_U=30)')
    parser.add_argument('--sensitivity', action='store_true',
                        help='Run sensitivity (K/C_U, Gamma/W)')
    parser.add_argument('--all', action='store_true',
                        help='Run everything')

    # Parameter overrides
    parser.add_argument('--W', type=float, default=None,
                        help='Override required mission work W')
    parser.add_argument('--K', type=int, default=None,
                        help='Override max attempts K')
    parser.add_argument('--CU', type=float, default=None,
                        help='Override uncompleted work penalty C_U')
    parser.add_argument('--Gamma', type=float, default=None,
                        help='Override shock resistance Gamma')
    parser.add_argument('--gamma', type=float, default=None,
                        help='Override deterioration factor gamma')

    args = parser.parse_args()

    # If no action specified, run evaluate
    if not any([args.evaluate, args.optimize, args.reproduce,
                args.sensitivity, args.all]):
        args.evaluate = True

    cfg = get_config(W_override=args.W, K_override=args.K,
                     C_U_override=args.CU, Gamma_override=args.Gamma,
                     gamma_override=args.gamma)

    print("=" * 70)
    print("OPTIMAL SYSTEM LOADING AND ABORTING IN MULTI-ATTEMPT MISSIONS")
    print("Levitin, Xing, and Dai")
    print("=" * 70)

    if args.evaluate or args.all:
        evaluate_sample_malps(cfg)

    if args.reproduce or args.all:
        reproduce_table3(cfg)

    if args.optimize or args.all:
        run_optimization(cfg)

    if args.sensitivity or args.all:
        sensitivity_K_CU(cfg)
        sensitivity_Gamma_W(cfg)


if __name__ == '__main__':
    main()
