"""
Experiments script — reproduce Tables 3-8 and Figures 4-9.
Paper: "Optimal System Loading and Aborting in Additive Multi-Attempt Missions"
       by Levitin, Xing, and Dai.

Usage:
    python experiments.py --fig5          Plot Figs 4/5 (single-attempt outcomes for n=1 and n=4; NO GA)
    python experiments.py --fig6          Tables 3-5 + Fig 6  (K=1..7 x CU sweep, W=10)
    python experiments.py --fig7          Fig 7  (weight distribution, K/CU sweep, W=10)
    python experiments.py --tables345     Tables 3/4/5 only (same GA run as --fig6)
    python experiments.py --fig8          Tables 6-8 + Fig 8  (Gamma/W sweep, CU=300, K=5)
    python experiments.py --fig9          Fig 9  (weight distribution, Gamma/W sweep)
    python experiments.py --tables678     Tables 6/7/8 only (same GA run as --fig8/9)
    python experiments.py --all           Run everything

GA hyper-params (balance speed vs quality):
    --maxiter N     GA generations per run   (default 30)
    --popsize  N    GA population multiplier (default 5)
    --workers  N    Parallel processes       (default 4)

All output (PNG figures + TXT tables) is saved to output/ folder.
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import get_config
from optimizer import optimize_malp, format_malp
from models.outcomes import compute_all_outcomes
from engines.analytical import compute_eml

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def compute_final_pmf(malp, cfg):
    """Build exact probability mass function of delivered work Omega at mission end."""
    K = len(malp)
    W = cfg['W']
    final_pmf = {}

    def add_to_final(work, prob):
        if prob < 1e-15:
            return
        w_k = min(int(round(work)), W)
        final_pmf[w_k] = final_pmf.get(w_k, 0.0) + prob

    ugf = {0: 1.0}
    for k in range(1, K + 1):
        m_k, xi_k, n_k = malp[k - 1]
        outcomes = compute_all_outcomes(m_k, xi_k, n_k, cfg)
        d_k, a_k, v_k, f_k = outcomes['d'], outcomes['a'], outcomes['v'], outcomes['f']
        w_n = cfg['w'][n_k]

        ugf_filtered = {}
        for g, p in ugf.items():
            if g >= W:
                add_to_final(g, p)
            else:
                ugf_filtered[g] = p

        if not ugf_filtered:
            break

        new_ugf = {}
        for g, p in ugf_filtered.items():
            add_to_final(g, p * f_k)           # system lost, work stays at g
            add_to_final(g + w_n, p * a_k)     # lost in RP, work = g + w_n

            if k == K:
                add_to_final(g, p * v_k)           # abort survival, last attempt
                add_to_final(g + w_n, p * d_k)     # full delivery, last attempt
            else:
                new_ugf[g + w_n] = new_ugf.get(g + w_n, 0.0) + p * d_k
                new_ugf[g] = new_ugf.get(g, 0.0) + p * v_k

        ugf = new_ugf

    return final_pmf


def get_survival_fn(pmf, W=10):
    """Return (xs, sf) where sf[i] = Pr(Omega >= xs[i])."""
    xs = list(range(W + 1))
    sf = [sum(p for g, p in pmf.items() if g >= x) for x in xs]
    return xs, sf


def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  -> saved {path}")


def fmt_malp_ratio(malp, cfg):
    """Format MALP as paper-style (m, xi/tau(n), n); no-abort shown as (-,n)."""
    parts = []
    for m, xi, n in malp:
        tau_n = cfg['tau'][n]
        if xi == 0 or xi < 1e-9:
            parts.append(f"(-,{n})")
        else:
            ratio = xi / tau_n if tau_n > 0 else 0.0
            parts.append(f"({m},{ratio:.2f},{n})")
    return "".join(parts)


# ─── Worker function (must be top-level for multiprocessing on Windows) ───────

def _ga_worker(args):
    """Top-level picklable GA worker for ProcessPoolExecutor."""
    K, CU, W, Gamma, gamma, maxiter, popsize = args
    cfg = get_config(W_override=W, K_override=K, C_U_override=CU,
                     Gamma_override=Gamma, gamma_override=gamma)
    res = optimize_malp(cfg, maxiter=maxiter, popsize=popsize, verbose=False)
    return K, CU, W, Gamma, res['eml'], res['malp']


def run_parallel(param_list, workers=4):
    """
    Run GA in parallel.
    param_list: list of (K, CU, W, Gamma, gamma, maxiter, popsize)
    Returns: dict keyed by (K, CU, W, Gamma) -> (eml, malp, cfg)
    """
    results = {}
    total = len(param_list)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as exe:
        futures = {exe.submit(_ga_worker, p): p for p in param_list}
        for fut in as_completed(futures):
            K, CU, W, Gamma, eml, malp = fut.result()
            cfg = get_config(W_override=W, K_override=K, C_U_override=CU,
                             Gamma_override=Gamma)
            results[(K, CU, W, Gamma)] = (eml, malp, cfg)
            done += 1
            print(f"  [{done}/{total}] K={K} CU={CU} W={W} Γ={Gamma:.2f}  EML={eml:.3f}",
                  flush=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 & 5 — Single attempt outcome probabilities (no GA)
# ─────────────────────────────────────────────────────────────────────────────

def do_fig45():
    """Fig 4 (n=1) and Fig 5 (n=4): outcome probabilities vs xi/tau and m."""
    print("\n[Fig 4/5] Single-attempt outcomes (no GA needed)...")
    cfg = get_config()
    xi_ratios = np.linspace(0, 1, 41)
    m_values = [1, 3, 5, 10]
    line_styles = {1: '-', 3: '--', 5: '-.', 10: ':'}
    outcome_labels = {
        'd': r'$d(m,\xi)$ — OP success & AV survives',
        'a': r'$a(m,\xi)$ — OP success, AV lost in RP',
        'v': r'$v(m,\xi)$ — Abort & AV survives RA',
        'f': r'$f(m,\xi)$ — AV lost in OP/RA',
    }

    for n in [1, 4]:
        tau_n = cfg['tau'][n]
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(f'Single Attempt Outcome Probabilities  (n={n},  loading level {n})',
                     fontsize=12)
        axes = axes.flatten()
        for ax, ok in zip(axes, ['d', 'a', 'v', 'f']):
            for m in m_values:
                probs = []
                for r in xi_ratios:
                    xi = r * tau_n
                    out = compute_all_outcomes(m, xi, n, cfg)
                    probs.append(out[ok])
                ax.plot(xi_ratios, probs, linestyle=line_styles[m],
                        color='black', label=f'm={m}', linewidth=1.4)
            ax.set_xlabel(r'$\xi/\tau(n)$')
            ax.set_ylabel('Probability')
            ax.set_title(outcome_labels[ok], fontsize=10)
            ax.legend(fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
        fignum = '4' if n == 1 else '5'
        savefig(f"fig{fignum}_outcomes_n{n}.png")
        print(f"  (Fig {fignum}) n={n} done.")


# ─────────────────────────────────────────────────────────────────────────────
# TABLES 3-5 + FIGURE 6 — K and CU sweep  (W=10)
# ─────────────────────────────────────────────────────────────────────────────

def do_tables345_fig6(maxiter=30, popsize=5, workers=4):
    """Tables 3/4/5 and Figure 6: sweep K=1..7, CU in {30,100,300,600,900,3000}."""
    K_values  = list(range(1, 8))
    CU_fig6   = [30, 100, 300, 600, 900, 3000]
    gamma_def = 0.99

    print(f"\n[Tables 3-5 + Fig 6] Parallel GA: K=1..7  CU={CU_fig6}  W=10")
    param_list = [
        (K, CU, 10, 0.93, gamma_def, maxiter, popsize)
        for CU in CU_fig6 for K in K_values
    ]
    raw = run_parallel(param_list, workers=workers)

    # Reshape for easy access
    results = {CU: {K: raw[(K, CU, 10, 0.93)] for K in K_values} for CU in CU_fig6}

    # ── Tables 3, 4, 5 ──
    tbl_path = os.path.join(OUTPUT_DIR, "tables_3_4_5.txt")
    with open(tbl_path, "w", encoding="utf-8") as fh:
        for tnum, CU in [(3, 30), (4, 300), (5, 3000)]:
            fh.write(f"\nTable {tnum}.  Best MALP for C_U={CU},  W=10\n")
            fh.write(f"{'K':>3}  {'E':>14}  MALP\n")
            fh.write("-" * 65 + "\n")
            for K in K_values:
                eml, malp, cfg = results[CU][K]
                ms = fmt_malp_ratio(malp, cfg)
                fh.write(f"{K:>3}  {eml:>14.3f}  {ms}\n")
            fh.write("\n")
    print(f"  -> saved {tbl_path}")

    # ── Figure 6 ──
    linestyles = {30: '-.', 100: '--', 300: '-', 600: (0, (5, 2)), 900: '-', 3000: ':'}
    plt.figure(figsize=(6, 7))
    for CU in CU_fig6:
        y = [results[CU][K][0] / CU for K in K_values]
        plt.plot(K_values, y, label=str(CU), linestyle=linestyles[CU],
                 color='black', linewidth=1.5)
    plt.xlabel('$K$', fontsize=12)
    plt.ylabel('$E/C_U$', fontsize=12)
    plt.title('Fig. 6  Normalized EML vs $K$\n(different $C_U$, $W=10$)', fontsize=11)
    plt.legend(title='$C_U$', fontsize=9)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    savefig("fig6_normalized_eml.png")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 7 — Delivered weight distribution (CU and K sweep, W=10)
# ─────────────────────────────────────────────────────────────────────────────

def do_fig7(results_K_CU=None, maxiter=30, popsize=5, workers=4):
    """Figure 7: Pr(Omega>=x) for CU in {30,300,3000} and K in {1,3,5,7}."""
    target_CUs = [30, 300, 3000]
    target_Ks  = [1, 3, 5, 7]
    linestyles_K = {1: '-', 3: '--', 5: '-.', 7: ':'}
    gamma_def = 0.99

    if results_K_CU is not None:
        results = results_K_CU
    else:
        print(f"\n[Fig 7] Parallel GA: K={target_Ks}, CU={target_CUs}, W=10")
        param_list = [
            (K, CU, 10, 0.93, gamma_def, maxiter, popsize)
            for CU in target_CUs for K in target_Ks
        ]
        raw = run_parallel(param_list, workers=workers)
        results = {CU: {K: raw[(K, CU, 10, 0.93)] for K in target_Ks} for CU in target_CUs}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for ax, CU in zip(axes, target_CUs):
        for K in target_Ks:
            if CU not in results or K not in results[CU]:
                continue
            eml, malp, cfg = results[CU][K]
            pmf = compute_final_pmf(malp, cfg)
            xs, sf = get_survival_fn(pmf, W=cfg['W'])
            ax.step(xs, sf, where='post', label=str(K),
                    color='black', linestyle=linestyles_K[K], linewidth=1.5)
        ax.set_title(f'$C_U$ = {CU}', fontsize=11)
        ax.set_xlabel('$x$', fontsize=11)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 0.65)
        ax.legend(title='K:', fontsize=8)
        ax.grid(True, linestyle=':', alpha=0.5)
    axes[0].set_ylabel(r'$\Pr(\Omega \geq x)$', fontsize=11)
    fig.suptitle('Fig. 7  Delivered weight distribution for different $C_U$ and $K$  ($W=10$)',
                 fontsize=11)
    plt.tight_layout()
    savefig("fig7_weight_dist_CU_K.png")


# ─────────────────────────────────────────────────────────────────────────────
# TABLES 6-8 + FIGURES 8 & 9 — Gamma and W sweep  (CU=300, K=5)
# ─────────────────────────────────────────────────────────────────────────────

def do_tables678_fig89(maxiter=30, popsize=5, workers=4):
    """Tables 6/7/8 and Figures 8/9: sweep Gamma in {0.90..1.00} for W in {10,6,4}."""
    CU = 300;  K = 5
    Gamma_values = [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
    W_values     = [10, 6, 4]
    gamma_def    = 0.99

    print(f"\n[Tables 6-8 + Fig 8/9] Parallel GA: CU={CU}, K={K}, W={W_values}, Γ={Gamma_values}")
    param_list = [
        (K, CU, W, Gamma, gamma_def, maxiter, popsize)
        for W in W_values for Gamma in Gamma_values
    ]
    raw = run_parallel(param_list, workers=workers)

    results = {W: {G: raw[(K, CU, W, G)] for G in Gamma_values} for W in W_values}

    # ── Tables 6, 7, 8 ──
    tbl_path = os.path.join(OUTPUT_DIR, "tables_6_7_8.txt")
    with open(tbl_path, "w", encoding="utf-8") as fh:
        for tnum, W in [(6, 10), (7, 6), (8, 4)]:
            fh.write(f"\nTable {tnum}.  Best MALP for C_U={CU}, K={K}, W={W}\n")
            fh.write(f"{'Gamma':>6}  {'E':>14}  MALP\n")
            fh.write("-" * 65 + "\n")
            for Gamma in Gamma_values:
                eml, malp, cfg = results[W][Gamma]
                ms = fmt_malp_ratio(malp, cfg)
                fh.write(f"{Gamma:>6.2f}  {eml:>14.3f}  {ms}\n")
            fh.write("\n")
    print(f"  -> saved {tbl_path}")

    # ── Figure 8: EML vs Gamma for different W ──
    linestyles_W = {10: '-', 6: '--', 4: ':'}
    plt.figure(figsize=(6, 5))
    for W in W_values:
        y = [results[W][G][0] for G in Gamma_values]
        plt.plot(Gamma_values, y, label=f'W={W}',
                 linestyle=linestyles_W[W], color='black', linewidth=1.5)
    plt.xlabel(r'$\Gamma$', fontsize=12)
    plt.ylabel('$E$', fontsize=12)
    plt.title('Fig. 8  EML vs Shock Resistance Factor $\\Gamma$\n'
              r'($C_U=300$, $K=5$)', fontsize=11)
    plt.legend(title='W', fontsize=9)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    savefig("fig8_eml_vs_gamma.png")

    # ── Figure 9: survival function for subsets of (Gamma, W) ──
    Gamma_for_fig9 = [0.90, 0.94, 0.98, 1.00]
    linestyles_G   = {0.90: '-', 0.94: '--', 0.98: '-.', 1.00: ':'}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for ax, W in zip(axes, W_values):
        for Gamma in Gamma_for_fig9:
            eml, malp, cfg = results[W][Gamma]
            pmf = compute_final_pmf(malp, cfg)
            xs, sf = get_survival_fn(pmf, W=cfg['W'])
            ax.step(xs, sf, where='post', label=f'Γ={Gamma:.2f}',
                    color='black', linestyle=linestyles_G[Gamma], linewidth=1.5)
        ax.set_title(f'W={W}', fontsize=11)
        ax.set_xlabel('$x$', fontsize=11)
        ax.set_xlim(0, 10)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=':', alpha=0.5)
    axes[0].set_ylabel(r'$\Pr(\Omega \geq x)$', fontsize=11)
    fig.suptitle('Fig. 9  Delivered weight distribution for different $\\Gamma$ and $W$\n'
                 r'($C_U=300$, $K=5$)', fontsize=11)
    plt.tight_layout()
    savefig("fig9_weight_dist_Gamma_W.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Reproduce paper tables and figures (output saved to output/ folder)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    ap.add_argument('--fig5',      action='store_true',
                    help='Figs 4+5: single-attempt outcomes for n=1 and n=4 (instant, no GA)')
    ap.add_argument('--fig6',      action='store_true',
                    help='Tables 3-5 + Fig 6  (K=1..7, CU sweep, W=10)')
    ap.add_argument('--fig7',      action='store_true',
                    help='Fig 7  (weight distribution, K/CU sweep, W=10)')
    ap.add_argument('--tables345', action='store_true',
                    help='Tables 3/4/5 only  (shares GA run with --fig6)')
    ap.add_argument('--fig8',      action='store_true',
                    help='Tables 6-8 + Fig 8  (Gamma sweep, CU=300, K=5)')
    ap.add_argument('--fig9',      action='store_true',
                    help='Fig 9  (weight distribution, Gamma/W sweep)')
    ap.add_argument('--tables678', action='store_true',
                    help='Tables 6/7/8 only  (shares GA run with --fig8/9)')
    ap.add_argument('--all',       action='store_true',
                    help='Run everything')
    ap.add_argument('--maxiter', type=int, default=30,
                    help='GA max generations per run  (default 30; increase for accuracy)')
    ap.add_argument('--popsize', type=int, default=5,
                    help='GA population multiplier (default 5; increase for accuracy)')
    ap.add_argument('--workers', type=int, default=4,
                    help='Parallel worker processes (default 4)')

    args = ap.parse_args()

    if not any([args.fig5, args.fig6, args.fig7, args.tables345,
                args.fig8, args.fig9, args.tables678, args.all]):
        ap.print_help()
        sys.exit(0)

    print(f"Output directory: {OUTPUT_DIR}")

    if args.all or args.fig5:
        do_fig45()

    results_K_CU = None
    if args.all or args.fig6 or args.tables345:
        results_K_CU = do_tables345_fig6(
            maxiter=args.maxiter, popsize=args.popsize, workers=args.workers)

    if args.all or args.fig7:
        do_fig7(results_K_CU=results_K_CU,
                maxiter=args.maxiter, popsize=args.popsize, workers=args.workers)

    if args.all or args.fig8 or args.fig9 or args.tables678:
        do_tables678_fig89(
            maxiter=args.maxiter, popsize=args.popsize, workers=args.workers)

    print("\nDone. All outputs saved to output/ folder.")


if __name__ == '__main__':
    main()
