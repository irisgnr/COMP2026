"""Summary figures for the L = 32 phi^4 benchmark (see PHI4_RESULTS.md).

Inputs, all written by benchmark_phi4.py with the split metric (14 columns:
lam, seed, then for metric in (all, bulk, k0): MCLMC sampling, NUTS sampling,
MCLMC incl. tuning, NUTS incl. warmup):
    benchmark_L32_split.npy    random starts,       lam 4.25, 4.0
    benchmark_L32_equil.npy    equilibrated starts, lam 4.0
    benchmark_L32_equil2.npy   equilibrated starts, lam 4.5, 4.25
Outputs:
    phi4_L32_equil_ratio.png   MCLMC/NUTS ratio vs lam, equilibrated starts
    phi4_L32_start_effect.png  ESS/grad, random vs equilibrated starts
"""
import numpy as np
import matplotlib.pyplot as plt

COL = {"bulk": 6, "k0": 10}                      # first column of each metric block
NAME = {"bulk": "bulk modes ($b_2$ on $k \\neq 0$)",
        "k0": "magnetization (autocorr. ESS of $|\\tilde\\phi_0|^2$)"}
MCLMC, NUTS = "#257de0", "#f47230"               # reference palette slots 1, 2
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

random = np.load("benchmark_L32_split.npy")
equil = np.vstack([np.load("benchmark_L32_equil.npy"), np.load("benchmark_L32_equil2.npy")])


def stats(rows, lam, col):
    v = rows[rows[:, 0] == lam, col]
    return v.mean(), v.min(), v.max(), v.std()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def errbar(ax, x, rows, lam_list, num, den=None, **kw):
    """mean with min-max bars over seeds of rows[:, num] (/ rows[:, den])."""
    m, lo, hi = [], [], []
    for lam in lam_list:
        sel = rows[rows[:, 0] == lam]
        v = sel[:, num] / sel[:, den] if den is not None else sel[:, num]
        m.append(v.mean()); lo.append(v.mean() - v.min()); hi.append(v.max() - v.mean())
    ax.errorbar(x, m, yerr=[lo, hi], capsize=3, lw=2, ms=7, **kw)


# --- Figure 1: ratio vs lambda, equilibrated starts --------------------------
lams = [4.0, 4.25, 4.5]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (off, title) in zip(axes, [(0, "sampling only"), (2, "incl. MCLMC tuning / NUTS warmup")]):
    style(ax)
    errbar(ax, np.array(lams) - 0.008, equil, lams, COL["bulk"] + off, COL["bulk"] + off + 1,
           fmt="-o", color=INK, label=NAME["bulk"])
    errbar(ax, np.array(lams) + 0.008, equil, lams, COL["k0"] + off, COL["k0"] + off + 1,
           fmt="--s", color=INK2, mfc="white", label=NAME["k0"])
    ax.axvline(4.25, color=INK2, lw=0.8, ls=":")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xticks(lams)
    ax.set_xlabel(r"$\lambda$   ($m^2=-4$, dotted line at $\lambda_c \approx 4.25$)", color=INK)
    ax.set_title(title, color=INK, loc="left")
    ax.set_ylim(0, 15)
axes[0].set_ylabel("MCLMC / NUTS efficiency ratio", color=INK)
axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right",
               bbox_to_anchor=(1.0, 0.09))
fig.suptitle(r"Lattice $\phi^4$, L = 32, equilibrated starts: mean and min-max over 3 seeds",
             color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("phi4_L32_equil_ratio.png", dpi=150)

# --- Figure 2: random vs equilibrated starts -----------------------------------
lams2 = [4.0, 4.25]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ("bulk", "k0")):
    style(ax)
    c = COL[metric]
    for rows, dx, fill, lab in ((random, -0.03, False, "random start"),
                                (equil, 0.03, True, "equilibrated start")):
        x = np.array(lams2) + dx
        errbar(ax, x - 0.006, rows, lams2, c, fmt="o", color=MCLMC,
               mfc=MCLMC if fill else "white", label=f"MCLMC, {lab}")
        errbar(ax, x + 0.006, rows, lams2, c + 1, fmt="s", color=NUTS,
               mfc=NUTS if fill else "white", label=f"NUTS, {lab}")
    ax.set_yscale("log")
    ax.set_xticks(lams2)
    ax.set_xlim(3.9, 4.35)
    ax.set_xlabel(r"$\lambda$", color=INK)
    ax.set_title(NAME[metric], color=INK, loc="left")
axes[0].set_ylabel("ESS per gradient, sampling only", color=INK)
axes[1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
fig.suptitle("L = 32: effect of the starting state (open = random, filled = equilibrated; "
             "min-max over 3 seeds)", color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("phi4_L32_start_effect.png", dpi=150)

# --- numbers for the write-up ----------------------------------------------------
print("ratio MCLMC/NUTS, mean (min-max) over seeds")
for label, rows, ls in (("equilibrated", equil, lams), ("random", random, lams2)):
    for lam in ls:
        sel = rows[rows[:, 0] == lam]
        parts = []
        for metric in ("bulk", "k0"):
            c = COL[metric]
            for off in (0, 2):
                r = sel[:, c + off] / sel[:, c + off + 1]
                parts.append(f"{metric}{'' if off == 0 else '+tune'} {r.mean():4.1f} "
                             f"({r.min():.1f}-{r.max():.1f}) sd {r.std():.1f}")
        print(f"{label:12} {lam:4.2f}  " + " | ".join(parts))
print("\nESS/grad sampling only, mean (min-max)")
for label, rows, ls in (("equilibrated", equil, lams), ("random", random, lams2)):
    for lam in ls:
        sel = rows[rows[:, 0] == lam]
        f = lambda c: f"{sel[:, c].mean():.4f} ({sel[:, c].min():.4f}-{sel[:, c].max():.4f})"
        print(f"{label:12} {lam:4.2f}  bulk MCLMC {f(6)} NUTS {f(7)} | "
              f"k0 MCLMC {f(10)} NUTS {f(11)}")
print("saved phi4_L32_equil_ratio.png, phi4_L32_start_effect.png")
