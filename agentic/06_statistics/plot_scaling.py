"""Combine the L = 16 and L = 32 phi^4 benchmarks into one figure.

Inputs (written by benchmark_phi4.py):
    benchmark_L16.npy        rows (lam, m_s, n_s, m_all, n_all)          full scan
    benchmark_L32_crit.npy   rows (lam, seed, m_s, n_s, m_all, n_all)    lam 4.5, 4.25, 4.0
    benchmark_L32.log        lam 6.0 and 5.0 rows of the L = 32 run that was stopped early
m_* = MCLMC, n_* = NUTS; _s = sampling only, _all = incl. tuning / warmup.
"""
import re
import numpy as np
import matplotlib.pyplot as plt

# reference palette slots 1-2 (light mode), text and grid inks
C = {16: "#257de0", 32: "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def load():
    l16 = np.load("benchmark_L16.npy")
    rows32 = [r[[0, 2, 3, 4, 5]] for r in np.load("benchmark_L32_crit.npy")]
    pat = re.compile(r"^\s*(\d\.\d+)\s+0\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+([\d.]+)")
    for line in open("benchmark_L32.log"):
        m = pat.match(line)
        if m:
            rows32.append([float(v) for v in m.groups()])
    l32 = np.array(sorted(rows32, key=lambda r: r[0]))
    return {16: l16[np.argsort(l16[:, 0])], 32: l32}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(4.25, color=INK2, lw=0.8, ls=":")
    ax.text(4.27, 0.97, r"$\lambda_c$", transform=ax.get_xaxis_transform(),
            color=INK2, va="top")


data = load()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))

for L, d in data.items():
    lam = d[:, 0]
    a1.plot(lam, d[:, 1], "-o", color=C[L], lw=2, ms=7, label=f"MCLMC, L = {L}")
    a1.plot(lam, d[:, 2], "--s", color=C[L], lw=2, ms=7, mfc="white", label=f"NUTS, L = {L}")
    a2.plot(lam, d[:, 1] / d[:, 2], "-o", color=C[L], lw=2, ms=7, label=f"sampling only, L = {L}")
    a2.plot(lam, d[:, 3] / d[:, 4], ":^", color=C[L], lw=2, ms=7, mfc="white",
            label=f"incl. tuning/warmup, L = {L}")

style(a1)
a1.set_yscale("log")
a1.set_ylabel(r"ESS per gradient  ($b_2 = 0.1$ on $|\tilde\phi_k|^2$)", color=INK)
a1.set_title("Efficiency, sampling only", color=INK, loc="left")
a1.legend(frameon=False, fontsize=9, labelcolor=INK)

style(a2)
a2.axhline(1, color=INK2, lw=0.8)
a2.set_ylim(0, None)
a2.set_ylabel("MCLMC / NUTS efficiency ratio", color=INK)
a2.set_title("Advantage of MCLMC over NUTS", color=INK, loc="left")
a2.legend(frameon=False, fontsize=9, labelcolor=INK)

for ax in (a1, a2):
    ax.set_xlabel(r"$\lambda$   ($m^2 = -4$)", color=INK)

fig.suptitle(r"Lattice $\phi^4$: MCLMC (BlackJAX) vs NUTS (NumPyro), one seed per point",
             color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("benchmark_L16_L32.png", dpi=150)

print(f"{'lam':>5} | {'L=16 ratio s / all':>18} | {'L=32 ratio s / all':>18}")
d16 = {r[0]: r for r in data[16]}
d32 = {r[0]: r for r in data[32]}
for lam in sorted(d16, reverse=True):
    f = lambda r: f"{r[1] / r[2]:5.1f} / {r[3] / r[4]:5.1f}" if r is not None else f"{'-':>13}"
    print(f"{lam:5.2f} | {f(d16[lam]):>18} | {f(d32.get(lam)):>18}")
print("saved benchmark_L16_L32.png")
