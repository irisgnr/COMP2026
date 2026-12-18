"""Figures for the CAMELS field-level vs CNN comparison at k < 1 h/Mpc.

Inputs:
    summary numbers (posterior mean +- sd) copied from camels_fieldlevel_run.log and camels_run2.log
    (field_level_camels.py does not save samples; the CNN numbers are also in the npz files below)
    ../09_CNN/cnn_kmax1_lin_predictions.npz   matched-filter CNN on all 405 CV maps
    ../09_CNN/Maps_Mtot_Nbody_IllustrisTNG_CV_z=0.00.npy   for each CV map's slab density
Outputs:
    camels_kmax1_estimates.png   Omega_m and sigma_8 estimates for CV simulation 0, map 0
    camels_kmax1_slab.png        matched CNN's Omega_m vs slab density over the 405 CV maps
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
CNN_DIR = HERE.parent / "09_CNN"
FIELD, CNN = "#257de0", "#f47230"          # reference palette slots 1-2
INK, INK2, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#f0f0f0"
TRUTH = (0.3, 0.8)
PRIOR_SD = 0.4 / np.sqrt(12)               # uniform priors of width 0.4: Om U[0.1,0.5], s8 U[0.6,1.0]

# (label, method, Om, sd, s8, sd, hollow)
ROWS = [
    ("Mock map: field-level", "field", 0.3375, 0.1101, 0.8043, 0.1167, False),
    ("CV map 0: field-level, error 0.1\n(not converged)", "field", 0.3858, 0.0715, 0.7683, 0.1116, True),
    ("CV map 0: field-level, error 0.2", "field", 0.3740, 0.0804, 0.7449, 0.1059, False),
    ("CV map 0: CNN, same 23 modes", "cnn", 0.381, 0.089, 0.772, 0.111, False),
    ("CV map 0: CNN, log map at k < 1", "cnn", 0.342, 0.091, 0.709, 0.091, False),
]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)


def estimates():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(ROWS))[::-1].astype(float)
    y[0] += 0.5                                          # gap between the mock row and the CV rows
    for ax, j, name in ((axes[0], 0, r"$\Omega_m$"), (axes[1], 1, r"$\sigma_8$")):
        t = TRUTH[j]
        ax.axvspan(t - PRIOR_SD, t + PRIOR_SD, color=BAND, zorder=0)
        ax.axvline(t, color=INK2, lw=1, ls="--", zorder=1)
        for yi, row in zip(y, ROWS):
            col = FIELD if row[1] == "field" else CNN
            m, s = row[2 + 2 * j], row[3 + 2 * j]
            ax.errorbar(m, yi, xerr=s, fmt="o" if row[1] == "field" else "s", ms=8, lw=2, capsize=0,
                        color=col, mfc="white" if row[6] else col, mec=col, mew=2, zorder=3)
        ax.set_xlabel(name, fontsize=11)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)
    axes[0].set_xlim(0.1, 0.55)
    axes[1].set_xlim(0.5, 1.0)
    axes[0].set_ylim(-0.6, y.max() + 1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in ROWS], fontsize=9, color=INK)
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    axes[1].text(TRUTH[1], y.max() + 0.75, "truth", ha="center", fontsize=8, color=INK2)
    axes[1].text(TRUTH[1] + PRIOR_SD, y.max() + 0.75, "prior ±1σ", ha="right", fontsize=8, color=INK2)
    h = [plt.Line2D([], [], color=FIELD, marker="o", ms=7, lw=2, label="field-level MCLMC (pmwd N-body)"),
         plt.Line2D([], [], color=CNN, marker="s", ms=7, lw=2, label="CNN")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.6, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "camels_kmax1_estimates.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def slab():
    p = np.load(CNN_DIR / "cnn_kmax1_lin_predictions.npz")
    maps = np.load(CNN_DIR / "Maps_Mtot_Nbody_IllustrisTNG_CV_z=0.00.npy", mmap_mode="r")
    rho = TRUTH[0] * 2.775e11 * (25 / 256) ** 2 * 5      # mean mass per pixel of a 5 Mpc/h slab at Om = 0.3
    dens = np.array([maps[i].mean() for i in range(len(maps))]) / rho
    om = p["pred_cv"][:, 0]
    r = np.corrcoef(dens, om)[0, 1]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.axhline(TRUTH[0], color=INK2, lw=1, ls="--", zorder=1)
    ax.scatter(dens, om, s=14, color=CNN, alpha=0.55, lw=0, zorder=2)
    ax.scatter(dens[0], om[0], s=70, color=CNN, ec="white", lw=1.5, marker="s", zorder=4)
    ax.errorbar(dens[0], 0.3740, yerr=0.0804, fmt="o", ms=8, color=FIELD, mec="white", mew=1.5, lw=2,
                capsize=0, zorder=5)
    ax.annotate("CV map 0", (dens[0], om[0]), xytext=(12, 10), textcoords="offset points",
                fontsize=9, color=INK)
    ax.text(dens.max(), TRUTH[0], "truth ", ha="right", va="bottom",
            fontsize=8, color=INK2)
    ax.set_xlabel("slab density / cosmic mean", fontsize=10)
    ax.set_ylabel(r"predicted $\Omega_m$", fontsize=10, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(INK2)
    h = [plt.Line2D([], [], color=CNN, marker="s", ls="", ms=6, label=f"CNN, same 23 modes (405 CV maps, r = {r:.2f})"),
         plt.Line2D([], [], color=FIELD, marker="o", ms=7, lw=2, label="field-level MCLMC, CV map 0")]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(HERE / "camels_kmax1_slab.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"slab density: map 0 {dens[0]:.3f}, all maps {dens.mean():.3f} +- {dens.std():.3f}; "
          f"corr(density, CNN Om) = {r:.2f}")


if __name__ == "__main__":
    estimates()
    slab()
    print("saved camels_kmax1_estimates.png, camels_kmax1_slab.png")
