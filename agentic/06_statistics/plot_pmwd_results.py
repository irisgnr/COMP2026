"""Figures for the pmwd 2LPT 16^3 benchmark (benchmark_pmwd.py).

Inputs (per-step records saved by benchmark_pmwd.py):
    benchmark_pmwd_lpt16.npz          NUTS, adjusted MCLMC, MCLMC with probe check at 5e-4
    benchmark_pmwd_lpt16_tight.npz    MCLMC with probe check at 1e-4
    benchmark_pmwd_lpt16_monitor.npz  MCLMC with block-by-block check (final version)
Outputs:
    pmwd_lpt16_posterior.png   Omega_m - sigma_8 posterior contours, 3 samplers
    pmwd_lpt16_chains.png      per-chain sigma_8 means, before and after the fix
    pmwd_lpt16_efficiency.png  ESS per gradient, 3 samplers
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from benchmark_pmwd import BURN, summarize
from field_level_gaussian import FID, PRIOR_HI, PRIOR_LO

MCLMC, NUTS, AMCLMC = "#257de0", "#f47230", "#00b894"   # reference palette slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def load(path, name):
    d = np.load(path)
    runs = []
    for c in range(100):
        k = f"{name}_chain{c}"
        if k not in d.files:
            break
        g = d[k + "_grads"]
        runs.append(dict(rec=d[k], grads_cum=np.array([g[0]]), warm_grads=g[1]))
    return runs


def pooled(runs):
    return np.concatenate([r["rec"][int(BURN * len(r["rec"])):] for r in runs])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


runs = {"MCLMC (block energy check)": (load("benchmark_pmwd_lpt16_monitor.npz", "mclmc"), MCLMC, "-"),
        "NUTS": (load("benchmark_pmwd_lpt16.npz", "nuts"), NUTS, "--"),
        "adjusted MCLMC": (load("benchmark_pmwd_lpt16.npz", "amclmc"), AMCLMC, ":")}

# ---------------------------------------------------------------- posterior
fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 2, width_ratios=(4, 1.2), height_ratios=(1.2, 4),
                      wspace=0.05, hspace=0.05)
ax = fig.add_subplot(gs[1, 0])
axx = fig.add_subplot(gs[0, 0], sharex=ax)
axy = fig.add_subplot(gs[1, 1], sharey=ax)
om = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 160)
s8 = np.linspace(0.6, PRIOR_HI[1], 160)
OM, S8 = np.meshgrid(om, s8)
for label, (rr, col, ls) in runs.items():
    x = pooled(rr)[:, :2]
    x = x[:: max(len(x) // 8000, 1)]                       # thin for the KDE
    kde = gaussian_kde(x.T)
    Z = kde(np.vstack([OM.ravel(), S8.ravel()])).reshape(OM.shape)
    zs = np.sort(Z.ravel())[::-1]
    cdf = np.cumsum(zs) / zs.sum()
    levels = sorted(zs[np.searchsorted(cdf, p)] for p in (0.95, 0.68))
    ax.contour(OM, S8, Z, levels=levels, colors=col, linestyles=ls, linewidths=2)
    axx.plot(om, gaussian_kde(x[:, 0])(om), color=col, ls=ls, lw=2, label=label)
    axy.plot(gaussian_kde(x[:, 1])(s8), s8, color=col, ls=ls, lw=2)
ax.plot(*FID, marker="*", ms=14, color=INK, mec="white", mew=1.5, ls="none")
ax.annotate("truth (0.3, 0.8)", FID, xytext=(10, -4), textcoords="offset points",
            color=INK, fontsize=9)
ax.set_xlabel(r"$\Omega_m$", color=INK)
ax.set_ylabel(r"$\sigma_8$", color=INK)
ax.set_xlim(PRIOR_LO[0], PRIOR_HI[0])
ax.set_ylim(0.6, PRIOR_HI[1])
for a in (ax, axx, axy):
    style(a)
plt.setp(axx.get_xticklabels(), visible=False)
plt.setp(axy.get_yticklabels(), visible=False)
axx.set_yticks([]); axy.set_xticks([])
axx.spines["left"].set_visible(False); axy.spines["bottom"].set_visible(False)
axx.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right",
           bbox_to_anchor=(1.32, 1.0))
fig.suptitle("pmwd 2LPT, 16$^3$: posterior of $(\\Omega_m, \\sigma_8)$, 68% and 95% contours",
             color=INK, fontsize=11, x=0.02, ha="left")
fig.text(0.02, 0.005, "4 chains per sampler, first 10% discarded; contours from a Gaussian KDE. "
         "The truth sits at the edge of the 68% region: this noisy data realization favors "
         "high $\\sigma_8$, and all three samplers agree.", color=INK2, fontsize=7.5)
fig.savefig("pmwd_lpt16_posterior.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- per-chain sigma_8
versions = [("MCLMC, probe check 5e-4", load("benchmark_pmwd_lpt16.npz", "mclmc"), MCLMC),
            ("MCLMC, probe check 1e-4", load("benchmark_pmwd_lpt16_tight.npz", "mclmc"), MCLMC),
            ("MCLMC, block check 1e-4", runs["MCLMC (block energy check)"][0], MCLMC),
            ("adjusted MCLMC", runs["adjusted MCLMC"][0], AMCLMC),
            ("NUTS", runs["NUTS"][0], NUTS)]
S_nuts = summarize(runs["NUTS"][0])
fig, ax = plt.subplots(figsize=(7.6, 3.8))
ax.axvspan(S_nuts["mean"][1] - 2 * S_nuts["se"][1], S_nuts["mean"][1] + 2 * S_nuts["se"][1],
           color=NUTS, alpha=0.12, lw=0)
ax.axvline(S_nuts["mean"][1], color=NUTS, lw=1, ls="--")
for i, (label, rr, col) in enumerate(versions):
    y = len(versions) - 1 - i
    S = summarize(rr)
    for r in rr:
        x = r["rec"][int(BURN * len(r["rec"])):, 1]
        ax.plot(x.mean(), y, "o", ms=7, mfc="white", mec=col, mew=1.5)
    ax.errorbar(S["mean"][1], y, xerr=2 * S["se"][1], fmt="D", ms=8, color=col,
                mec="white", mew=1, capsize=0, lw=2)
ax.set_yticks(range(len(versions)))
ax.set_yticklabels([v[0] for v in versions][::-1], color=INK)
ax.set_xlabel(r"posterior mean of $\sigma_8$", color=INK)
style(ax)
ax.grid(False, axis="y")
ax.set_title(r"$\sigma_8$ per chain (circles) and pooled mean $\pm$ 2 MC errors (diamonds)",
             color=INK, fontsize=10, loc="left")
fig.text(0.01, -0.03, "Shaded band: NUTS pooled mean ± 2 MC errors. The high MCLMC chains in the "
         "first two rows ran with energy error near the tuning target; the block check catches them.",
         color=INK2, fontsize=7.5)
fig.savefig("pmwd_lpt16_chains.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- efficiency
metrics = [r"$(\Omega_m, \sigma_8)$, worse of 2", "field power,\nworst k bin",
           "field power,\nmedian k bin"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
w = 0.26
for a, (title, key) in zip(axes, [("sampling only", "grads_s"),
                                  ("including tuning / warmup", "grads_all")]):
    for j, (label, (rr, col, _)) in enumerate(runs.items()):
        S = summarize(rr)
        e = S["ess"]
        vals = np.array([e[:2].min(), e[2:].min(), np.median(e[2:])]) / S[key]
        xs = np.arange(3) + (j - 1) * w
        a.bar(xs, vals, width=w - 0.03, color=col, label=label, edgecolor="white", lw=0)
        for xv, v in zip(xs, vals):
            a.text(xv, v * 1.08, f"{v:.1e}".replace("e-0", "e-"), ha="center", va="bottom",
                   fontsize=7, color=INK)
    a.set_yscale("log")
    a.set_xticks(range(3))
    a.set_xticklabels(metrics, color=INK, fontsize=9)
    a.set_title(title, color=INK, fontsize=10, loc="left")
    style(a)
    a.grid(False, axis="x")
axes[0].set_ylabel("effective samples per gradient", color=INK)
axes[0].set_ylim(1e-4, 8e-2)
axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
fig.suptitle("pmwd 2LPT, 16$^3$: sampling efficiency (higher is better)", color=INK,
             fontsize=11, x=0.01, ha="left")
fig.text(0.01, -0.04, "Autocorrelation ESS summed over 4 chains, divided by gradients spent. "
         "ESS of 2 parameters from 4 chains is uncertain by roughly ±30%.", color=INK2, fontsize=7.5)
fig.tight_layout()
fig.savefig("pmwd_lpt16_efficiency.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote pmwd_lpt16_posterior.png, pmwd_lpt16_chains.png, pmwd_lpt16_efficiency.png")
