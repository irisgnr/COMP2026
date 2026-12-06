"""
Infer the cosmological parameters Omega_m and sigma_8 from 2D dark-matter maps (CAMELS, IllustrisTNG
N-body) with a convolutional neural network, and compare it with the matter power spectrum P(k).

Run everything with:

    python cosmo_CNN.py

The data files are looked up in the folder of this script, so it can be started from anywhere.

Sections (each optional one can be switched off in CONFIG below):
  1. Data, train/validation/test split, preprocessing
  2. CNN on the full-resolution maps: train, test, check on the CV set
  3. Power-spectrum baseline: a small network trained on P(k) instead of the map
  4. Baseline sanity check: the same P(k) features fitted with ridge regressions
  5. Scale-cutoff test with a log-density filter (retrains the CNN for each cutoff)
  6. Scale-cutoff test with a linear-density filter (retrains the CNN for each cutoff)
  7. Fisher forecast: the best error any P(k)-based method could reach
  8. Bootstrap error bars and the final scale-cutoff plot
  9. Baryon test: run every model trained on N-body maps on the hydrodynamic (gas + stars + dark matter)
     IllustrisTNG maps of the same test universes, and measure how much the predictions shift
 10. Train on hydro maps: a CNN (and P(k) models) trained on the hydro maps, so they must learn cosmology
     whatever the feedback; tested on hydro and N-body maps
 11. Neural posterior estimation (simulation-based inference): a compressor CNN trained on 600 simulations,
     then a normalizing flow trained on 200 OTHER simulations that turns the CNN's output into a full posterior
     for (Omega_m, sigma_8); calibration (coverage) tests, convergence tests, the Omega_m-sigma_8
     degeneracy, and a CV-set test of what correlates the two estimates. Needs the sbi package (pip install sbi)

Sections 1-3 always run (the others need them). To run only some of the others, list them:

    python cosmo_CNN.py --sections 10        # sections 1-3 and 10
    python cosmo_CNN.py --sections 5 6 9     # sections 1-3, 5, 6 and 9
    python cosmo_CNN.py --sections 11        # sections 1-3 and the neural posterior estimation

Runtime on a CPU: about 4-4.5 hours from scratch, almost all of it in the eight CNN trainings.
Trained CNNs are saved as .pt files and the power spectra as pk_features*.npz. Later runs load them
instead of recomputing, which takes roughly 45-60 minutes for everything. Delete a .pt file to retrain
that network. Figures are saved to the figures/ folder; no plot windows open.
"""

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tnf


# ==================================================================================================
# CONFIG
# ==================================================================================================
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
MAPS_LH = HERE / "Maps_Mtot_Nbody_IllustrisTNG_LH_z=0.00.npy"
PARAMS_LH = HERE / "params_LH_Nbody_IllustrisTNG.txt"
MAPS_CV = HERE / "Maps_Mtot_Nbody_IllustrisTNG_CV_z=0.00.npy"
PARAMS_CV = HERE / "params_CV_Nbody_IllustrisTNG.txt"
PK_FILE = HERE / "pk_features.npz"
PK_FILE_HYDRO = HERE / "pk_features_hydro.npz"
MAPS_HYDRO = HERE / "Maps_Mtot_IllustrisTNG_LH_z=0.00.npy"     # hydro twins of the N-body LH simulations
PARAMS_HYDRO = HERE / "params_LH_IllustrisTNG.txt"
# Units: the N-body maps store mass per PIXEL, the hydro maps mass per (Mpc/h)^2 (they are ~104.86x larger).
# Multiplying the hydro maps by the pixel area (Mpc/h)^2 puts them in the same units.
PIX_AREA = (25.0 / 256) ** 2
FEEDBACK_NAMES = ["A_SN1", "A_AGN1", "A_SN2", "A_AGN2"]       # supernova and AGN feedback strengths

SPLIT_SEED = 42        # fixed seed so the split by simulation is reproducible
CHUNK = 250            # maps read from disk at a time, to keep memory use low

# CNN training (all CNNs use the same settings; changing them means deleting the saved .pt files)
EPOCHS = 10            # one epoch = one pass over the 12000 training maps
BATCH = 64
LR = 1e-3
CNN_WIDTH = 8          # channels of the first conv block (16 is more accurate but ~3x slower)

# Scales
BOX = 25.0                              # CAMELS box size in Mpc/h (the maps are 256 px across)
K_F = 2 * np.pi / BOX                   # fundamental mode, ~0.25 h/Mpc
K_NYQ = np.pi * 128 / BOX               # Nyquist frequency of the 128x128 maps the CNN sees, ~16 h/Mpc
CUTOFFS = [1.0, 2.0, 4.0, 8.0, K_NYQ]   # k_max values (h/Mpc) for the P(k) models
LOG_CUTS = [2.0, 4.0, 8.0]              # k_max values for the log-filter CNNs (each is a ~25 min retraining)
LIN_CUTS = [2.0, 4.0, 8.0]              # k_max values for the linear-filter CNNs (same)

N_BOOT = 1000          # bootstrap resamples

# Optional sections: set to False to skip
RUN_BASELINE_CHECK = True   # section 4
RUN_LOG_CUTOFF = True       # section 5
RUN_LINEAR_CUTOFF = True    # section 6
RUN_FISHER = True           # section 7
RUN_BOOTSTRAP = True        # section 8 (error bars; the final plot is always made)
RUN_HYDRO = True            # section 9 (skipped automatically if the hydro files are missing)
RUN_TRAIN_HYDRO = True      # section 10 (one more ~30 min CNN training; skipped if the hydro files are missing)
RUN_NPE = True              # section 11 (one more ~25 min CNN training, then ~10 min of flows and tests)

# Section 11: neural posterior estimation
N_CNN_SIMS = 600            # the compressor CNN trains on sims[:600] of the 800 training sims ...
N_NPE_VAL_SIMS = 30         # ... the NPE on the other 200: 170 for training, 30 for early stopping
NPE_USE_CNN_VAL = True      # also train the NPE on the 100 CNN-validation sims (270 in all). They only chose the
                            # compressor's best epoch, never fitted its weights, so this barely leaks anything
PRIOR_LO = np.array([0.1, 0.6])     # the uniform LH prior on (Omega_m, sigma_8)
PRIOR_HI = np.array([0.5, 1.0])
NPE_FLOW = "maf"            # density estimator: "maf" (masked autoregressive flow, fast) or "nsf" (spline flow, ~8x slower)
NPE_HIDDEN, NPE_TRANSFORMS = 64, 5  # flow size
NPE_SEEDS = 3               # independent NPE trainings (the first is used for the results; all for stability)
NPE_SAMPLES = 2000          # posterior samples per test map
NPE_CONV_FRACS = [0.25, 0.5, 1.0]   # fractions of the NPE training sims for the convergence test

NAMES = ["Omega_m", "sigma_8"]
BLUE, ORANGE, GREEN, GRAY = "#3b6fb6", "#d0743c", "#4a9a5b", "0.5"


# ==================================================================================================
# Small helpers
# ==================================================================================================
def section(title):
    print(f"\n{'=' * 90}\n{title}   [{time.strftime('%H:%M:%S')}]\n{'=' * 90}", flush=True)


def save_fig(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure {FIG_DIR / name}")


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


class Data:
    """Everything shared between the sections: maps, labels, the split, and the CNN inputs."""

    def norm(self, y):
        """Rescale (Omega_m, sigma_8) to [0, 1] so both get equal weight in the loss."""
        return (y - self.y_lo) / self.y_span

    def denorm(self, y):
        return y * self.y_span + self.y_lo


# ==================================================================================================
# 1. Data and preprocessing
# ==================================================================================================
def sim_to_map_indices(sim_ids, maps_per_sim=15):
    """The 15 projections of each simulation are stored consecutively."""
    return (sim_ids[:, None] * maps_per_sim + np.arange(maps_per_sim)).ravel()


def log_chunks(m, idx, scale=1.0):
    """Yield log10 of the maps m[idx] * scale in chunks. The matter density spans several orders of
    magnitude, so the log is a much better input for the network than raw values.
    `scale` converts units (PIX_AREA for the hydro maps)."""
    for i in range(0, len(idx), CHUNK):
        c = np.log10(np.asarray(m[idx[i:i + CHUNK]], dtype=np.float32))
        yield c if scale == 1.0 else c + np.float32(np.log10(scale))


def log_stats(m, idx, scale=1.0):
    """Mean and standard deviation of log10(map * scale) over the maps m[idx]."""
    tot, tot2, n = 0.0, 0.0, 0
    for c in log_chunks(m, idx, scale):
        c = c.astype(np.float64)
        tot += c.sum()
        tot2 += (c ** 2).sum()
        n += c.size
    mean = tot / n
    return mean, np.sqrt(tot2 / n - mean ** 2)


def prepare(m, idx, norm_mean, norm_std, scale=1.0):
    """Standardized log10 maps, averaged down to 128x128 (4x faster training), as a float16 tensor
    of shape (N, 1, 128, 128). float16 halves the RAM; batches are converted to float32 for training."""
    X = np.empty((len(idx), 1, 128, 128), dtype=np.float16)
    for i, c in zip(range(0, len(idx), CHUNK), log_chunks(m, idx, scale)):
        assert np.isfinite(c).all(), "map has zero or negative pixels; log10 failed"
        z = torch.from_numpy(((c - norm_mean) / norm_std).astype(np.float16)).float()[:, None]
        X[i:i + len(c)] = tnf.avg_pool2d(z, 2).half().numpy()
    return torch.from_numpy(X)


def load_data(device):
    d = Data()
    d.device = device
    d.maps = np.load(MAPS_LH, mmap_mode="r")             # (15000, 256, 256): 1000 sims x 15 projections
    d.params = np.loadtxt(PARAMS_LH, comments="#")       # (1000, 6): Omega_m, sigma_8, A_SN1, A_AGN1, A_SN2, A_AGN2
    print(f"LH maps {d.maps.shape}, params {d.params.shape} (only Omega_m and sigma_8 matter for N-body)")

    # Split by SIMULATION, so the 15 maps of one universe never end up in both training and test
    rng = np.random.default_rng(SPLIT_SEED)
    sims = rng.permutation(len(d.params))
    d.train_idx = sim_to_map_indices(sims[:800])
    d.val_idx = sim_to_map_indices(sims[800:900])
    d.test_idx = sim_to_map_indices(sims[900:])
    d.labels = np.repeat(d.params[:, :2], 15, axis=0)    # per-map labels
    sims_in = lambda idx: set(idx // 15)
    assert sims_in(d.train_idx).isdisjoint(sims_in(d.val_idx))
    assert sims_in(d.train_idx).isdisjoint(sims_in(d.test_idx))
    assert sims_in(d.val_idx).isdisjoint(sims_in(d.test_idx))
    assert len(np.unique(np.concatenate([d.train_idx, d.val_idx, d.test_idx]))) == len(d.maps)
    print(f"split OK: {len(d.train_idx)} train / {len(d.val_idx)} val / {len(d.test_idx)} test maps, "
          "every simulation in exactly one set")

    # Normalization statistics from TRAINING maps only (a random subset is plenty), so test data never leaks in
    d.norm_mean, d.norm_std = log_stats(d.maps, np.sort(rng.choice(d.train_idx, 1500, replace=False)))
    print(f"log10(map) mean {d.norm_mean:.3f}, std {d.norm_std:.3f}")

    d.y_lo, d.y_hi = d.params[:, :2].min(0), d.params[:, :2].max(0)
    d.y_span = d.y_hi - d.y_lo
    t0 = time.time()
    d.X_train, d.X_val, d.X_test = (prepare(d.maps, i, d.norm_mean, d.norm_std)
                                    for i in (d.train_idx, d.val_idx, d.test_idx))
    d.Y_train, d.Y_val, d.Y_test = (torch.tensor(d.norm(d.labels[i]), dtype=torch.float32)
                                    for i in (d.train_idx, d.val_idx, d.test_idx))
    d.truth_test = d.labels[d.test_idx]
    print(f"prepared CNN inputs {tuple(d.X_train.shape)} etc. in {time.time() - t0:.0f}s")

    # CV set: 27 simulations, all at ONE cosmology (Omega_m=0.3, sigma_8=0.8), different random initial conditions
    d.maps_cv = np.load(MAPS_CV, mmap_mode="r")
    d.params_cv = np.loadtxt(PARAMS_CV, comments="#")
    d.fid = d.params_cv[0, :2]
    d.X_cv = prepare(d.maps_cv, np.arange(len(d.maps_cv)), d.norm_mean, d.norm_std)

    d.lin_stats = {}        # standardization of the linear-filter maps, per k_max (sections 6 and 9)
    d.pk_models = {}        # trained P(k) networks, per (features, k_max) (sections 3 and 9)
    return d


# ==================================================================================================
# 2. The CNN
# ==================================================================================================
def conv_block(c_in, c_out):
    """Two 3x3 convolutions, then a stride-2 convolution that halves the image size.
    Circular padding because the simulation box is periodic: the maps wrap around at the edges."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="circular", bias=False),
        nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2),
        nn.Conv2d(c_out, c_out, 3, padding=1, padding_mode="circular", bias=False),
        nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2),
        nn.Conv2d(c_out, c_out, 2, stride=2, bias=False),
        nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2),
    )


class CosmoCNN(nn.Module):
    """Map -> (mean, log variance) for (Omega_m, sigma_8). Six blocks, each halving the image
    (128 -> 2 pixels for the 128x128 inputs), then global average pooling and a small fully connected head."""

    def __init__(self, width=CNN_WIDTH, dropout=0.3):
        super().__init__()
        w = width
        chans = [1, w, 2 * w, 4 * w, 8 * w, 16 * w, 16 * w]
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(chans[-1], 128), nn.LeakyReLU(0.2),
            nn.Dropout(dropout), nn.Linear(128, 4),
        )

    def forward(self, x):
        out = self.head(self.features(x))
        return out[:, :2], out[:, 2:].clamp(-12, 4)    # mean, log variance


def gaussian_nll(mean, log_var, y):
    """Negative log-likelihood of y under N(mean, exp(log_var)). Training on this instead of MSE
    makes the network also learn an error bar for each prediction."""
    return (0.5 * log_var + 0.5 * (y - mean) ** 2 / log_var.exp()).mean()


def nll_numpy(mean, sigma, y):
    return np.mean(np.log(sigma) + 0.5 * ((y - mean) / sigma) ** 2)


def augment(x):
    """The universe has no preferred direction, so a rotated or mirrored map has the same
    Omega_m and sigma_8. Random rotations by 90 degrees and flips give 8x more distinct training maps."""
    x = torch.rot90(x, int(torch.randint(4, (1,))), dims=(2, 3))
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def predict_net(net, X, device, bs=256):
    """Return (mean, sigma) in normalized label units for every map in X."""
    net.eval()
    means, sigmas = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            m, log_var = net(X[i:i + bs].to(device).float())
            means.append(m.cpu())
            sigmas.append((0.5 * log_var).exp().cpu())
    return torch.cat(means).numpy(), torch.cat(sigmas).numpy()


def train_cnn(Xtr, Ytr, Xva, Yva, ckpt, device, epochs=EPOCHS, seed=0):
    """Train a fresh CosmoCNN: AdamW with a one-cycle learning-rate schedule, keeping the weights with
    the best validation loss, which are written to `ckpt`. If `ckpt` already exists it is loaded instead
    of retraining (delete the file to retrain). Returns (net, history); history is None when loaded."""
    torch.manual_seed(seed)
    net = CosmoCNN().to(device)
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"  loaded {ckpt.name} (delete it to retrain)")
        return net, None
    print(f"  training {ckpt.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {epochs} epochs")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * math.ceil(len(Xtr) / BATCH))
    history = {"train": [], "val": []}
    best, best_state = np.inf, None
    for epoch in range(epochs):
        net.train()
        t0, running = time.time(), 0.0
        order = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BATCH):
            b = order[i:i + BATCH]
            mean, log_var = net(augment(Xtr[b].to(device).float()))
            loss = gaussian_nll(mean, log_var, Ytr[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(b)
        vm, vs = predict_net(net, Xva, device)
        vl = nll_numpy(vm, vs, Yva.numpy())
        history["train"].append(running / len(Xtr))
        history["val"].append(vl)
        improved = vl < best
        if improved:
            best, best_state = vl, copy.deepcopy(net.state_dict())
        print(f"  epoch {epoch + 1:2d} | train {history['train'][-1]:.3f} | val {vl:.3f} | {time.time() - t0:.0f}s"
              + ("  *best" if improved else ""), flush=True)
    net.load_state_dict(best_state)
    torch.save(best_state, ckpt)
    return net, history


def metrics(pred, sig, truth):
    """Test RMSE and 1-sigma coverage (fraction of truths within the predicted error bar), physical units."""
    return np.sqrt(np.mean((pred - truth) ** 2, axis=0)), np.mean(np.abs(pred - truth) < sig, axis=0)


def record(results, test_preds, key, kmax, d, mean_n, sig_n=None):
    """Store a model's test RMSE/coverage (for the plots) and its test predictions (for the bootstrap)."""
    pred = d.denorm(mean_n)
    sig = sig_n * d.y_span if sig_n is not None else np.full_like(pred, np.nan)
    results.setdefault(key, {})[kmax] = metrics(pred, sig, d.truth_test)
    test_preds.setdefault(key, {})[kmax] = pred
    return results[key][kmax]


def plot_training(history, name):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train"], color=BLUE, lw=2, label="train")
    ax.plot(history["val"], color=ORANGE, lw=2, ls="--", label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Gaussian negative log-likelihood")
    ax.set_title("Training curve")
    ax.legend(frameon=False)
    clean_axes(ax)
    save_fig(fig, name)


def evaluate_main_cnn(d, pred, sig, fig_name="pred_vs_true.png", title_note=""):
    """Print test metrics of a full-resolution CNN and plot predicted vs. true values."""
    true = d.truth_test
    # Each sim has 15 maps of the same universe; average them to get one estimate per simulation
    sim_mean = pred.reshape(-1, 15, 2).mean(1)
    sim_sig = sig.reshape(-1, 15, 2).mean(1)      # typical single-map uncertainty
    sim_true = true.reshape(-1, 15, 2)[:, 0]
    for j, name in enumerate(NAMES):
        err = pred[:, j] - true[:, j]
        rmse = np.sqrt(np.mean(err ** 2))
        r2 = 1 - np.sum(err ** 2) / np.sum((true[:, j] - true[:, j].mean()) ** 2)
        rel = np.mean(np.abs(err) / true[:, j])
        within = np.mean(np.abs(err) < sig[:, j])     # should be ~0.68 if sigma is calibrated
        rmse_sim = np.sqrt(np.mean((sim_mean[:, j] - sim_true[:, j]) ** 2))
        print(f"  {name}: RMSE {rmse:.4f} | mean rel. error {100 * rel:.1f}% | R^2 {r2:.3f} "
              f"| truth within 1 sigma: {100 * within:.0f}% | RMSE of 15-map average {rmse_sim:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for j, (ax, name) in enumerate(zip(axes, NAMES)):
        lo, hi = d.y_lo[j], d.y_hi[j]
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=1, zorder=0)          # perfect prediction
        ax.errorbar(sim_true[:, j], sim_mean[:, j], yerr=sim_sig[:, j], fmt="o", ms=4,
                    color=BLUE, ecolor=BLUE, elinewidth=1, alpha=0.7, capsize=0)
        ax.set_xlabel(f"true {name}")
        ax.set_ylabel(f"predicted {name}")
        ax.set_title(f"{name}: test set, one point per simulation{title_note}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        clean_axes(ax)
    fig.tight_layout()
    save_fig(fig, fig_name)


# ==================================================================================================
# 3. Power spectrum
# ==================================================================================================
def pk_binning():
    """|k| of every Fourier pixel of a 256x256 map, log-spaced bins from K_F to K_NYQ (the cutoffs are
    bin edges), and the averaging matrix W that turns |delta_k|^2 into binned P(k)."""
    n = np.fft.fftfreq(256) * 256
    kmag = np.sqrt(n[:, None] ** 2 + n[None, :] ** 2) * K_F
    kflat = kmag.ravel()
    edges = np.unique(np.concatenate([np.geomspace(0.999 * K_F, K_NYQ, 26), CUTOFFS]))
    bin_of = np.digitize(kflat, edges) - 1               # k=0 and k>K_NYQ fall outside the bins
    inside = (bin_of >= 0) & (bin_of < len(edges) - 1)
    onehot = np.zeros((kflat.size, len(edges) - 1))
    onehot[np.where(inside)[0], bin_of[inside]] = 1
    counts = onehot.sum(0)
    keep = counts > 0                                    # the lowest-k log bins can contain no modes
    return dict(kmag=kmag, edges=edges,
                W=onehot[:, keep] / counts[keep],        # averaging matrix: pixel |delta_k|^2 -> bin average
                k_hi=edges[1:][keep],                    # upper edge of each kept bin
                k_mid=np.sqrt(edges[:-1] * edges[1:])[keep])


def pk_of_maps(m, W, idx=None, scale=1.0):
    """log10 P(k) of the overdensity and log10 of the mean density, for the maps m[idx] (default: all).
    `scale` converts units; it changes only the mean density, not P(k) of the overdensity."""
    idx = np.arange(len(m)) if idx is None else idx
    lp, lm = np.empty((len(idx), W.shape[1])), np.empty(len(idx))
    for i in range(0, len(idx), CHUNK):
        c = np.asarray(m[idx[i:i + CHUNK]], dtype=np.float64) * scale
        mean = c.mean(axis=(1, 2))
        delta = c / mean[:, None, None] - 1                        # overdensity field
        P = np.abs(np.fft.fft2(delta)) ** 2 * BOX ** 2 / 256 ** 4   # P(k) in (Mpc/h)^2
        lp[i:i + len(c)] = np.log10(P.reshape(len(c), -1) @ W)
        lm[i:i + len(c)] = np.log10(mean)
    return lp, lm


def load_or_compute_pk(maps, pk, cache=PK_FILE, scale=1.0):
    """P(k) features of all maps, cached in `cache` (recomputed if the k-bins changed)."""
    if cache.exists():
        f = np.load(cache)
        if np.array_equal(f["edges"], pk["edges"]):
            print(f"  loaded {cache.name}")
            return f["log_pk"], f["log_mean"]
    t0 = time.time()
    log_pk, log_rho = pk_of_maps(maps, pk["W"], scale=scale)
    np.savez(cache, log_pk=log_pk, log_mean=log_rho, edges=pk["edges"])
    print(f"  computed P(k) for {len(maps)} maps in {time.time() - t0:.0f}s, saved {cache.name}")
    return log_pk, log_rho


def feats(lp, lm, kmax, with_mean, k_hi):
    """P(k) bins entirely below k_max, optionally plus the log mean density."""
    F = lp[:, k_hi <= kmax * (1 + 1e-9)]
    return np.column_stack([F, lm]) if with_mean else F


def plot_pk(d, pk):
    """Sanity check: P(k) should rise with sigma_8 (amplitude of fluctuations)."""
    lo8, hi8 = d.labels[:, 1] < 0.7, d.labels[:, 1] > 0.9
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(pk["k_mid"], 10 ** d.log_pk[lo8].mean(0), color=BLUE, lw=2, label="sigma_8 < 0.7")
    ax.loglog(pk["k_mid"], 10 ** d.log_pk[hi8].mean(0), color=ORANGE, lw=2, ls="--", label="sigma_8 > 0.9")
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel("P(k) [(Mpc/h)^2]")
    ax.set_title("Mean 2D power spectrum")
    ax.legend(frameon=False)
    clean_axes(ax)
    save_fig(fig, "power_spectrum.png")


def train_mlp(F_tr, Ytr, F_va, Yva, epochs=150, seed=0):
    """MLP (multilayer perceptron: a small fully connected network) on summary statistics, trained with the
    same Gaussian-NLL loss as the CNN so the two are directly comparable.
    Returns a function F -> (mean, sigma), normalized units."""
    torch.manual_seed(seed)
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-12          # standardize features with TRAINING stats
    to_t = lambda F: torch.tensor((F - mu) / sd, dtype=torch.float32)
    Xtr, Xva = to_t(F_tr), to_t(F_va)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.LeakyReLU(0.2),
                        nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    split = lambda out: (out[:, :2], out[:, 2:].clamp(-12, 4))
    best, best_state = np.inf, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            b = perm[i:i + 256]
            loss = gaussian_nll(*split(net(Xtr[b])), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = gaussian_nll(*split(net(Xva)), Yva).item()
        if vl < best:                                    # keep the best-validation weights
            best, best_state = vl, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)

    @torch.no_grad()
    def predict_fn(F):
        m, lv = split(net(to_t(F)))
        return m.numpy(), (0.5 * lv).exp().numpy()
    return predict_fn


# ==================================================================================================
# 4. Ridge regressions (baseline sanity check)
# ==================================================================================================
def ridge_predict(F_tr, ytr, F_va, yva, F_te, quadratic=False, lambdas=10.0 ** np.arange(-4, 5)):
    """Ridge (L2-regularized linear) regression of the normalized labels on the features.
    quadratic=True adds all pairwise products of the features, which allows some curvature.
    The regularization strength is picked on the validation set. Returns test predictions (normalized)."""
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-12

    def design(F):
        Z = (F - mu) / sd
        if quadratic:
            i, j = np.triu_indices(Z.shape[1])
            Z = np.column_stack([Z, Z[:, i] * Z[:, j]])
        return np.column_stack([np.ones(len(Z)), Z])

    Ztr, Zva, Zte = design(F_tr), design(F_va), design(F_te)
    best = None
    for lam in lambdas:
        A = Ztr.T @ Ztr + lam * np.eye(Ztr.shape[1])
        A[0, 0] -= lam                                   # don't penalize the intercept
        w = np.linalg.solve(A, Ztr.T @ ytr)
        val_mse = np.mean((Zva @ w - yva) ** 2)
        if best is None or val_mse < best[0]:
            best = (val_mse, w)
    return Zte @ best[1]


# ==================================================================================================
# 5./6. Scale-cutoff filters
# ==================================================================================================
def lowpass(X, kmax, bs=500):
    """Log-density filter: remove every Fourier mode with |k| > kmax (h/Mpc) from a stack of
    standardized log maps (N, 1, npix, npix)."""
    npix = X.shape[-1]
    n = torch.fft.fftfreq(npix) * npix
    kgrid = torch.sqrt(n[:, None] ** 2 + n[None, :] ** 2) * K_F
    mask = (kgrid <= kmax).float()
    out = torch.empty_like(X)
    for i in range(0, len(X), bs):
        x = X[i:i + bs].float()
        out[i:i + bs] = torch.fft.ifft2(torch.fft.fft2(x) * mask).real.to(X.dtype)
    return out


def linear_filter_log(m, idx, kmax, kgrid256, norm_mean, scale=1.0):
    """Linear-density filter for the maps m[idx] * scale: raw map -> Gaussian smoothing with R = 2/k_max
    -> log10 -> 128x128. A Gaussian kernel is positive, so the smoothed density stays positive and the log
    needs no clipping. Modes at 1.5*k_max keep ~1% of their amplitude and at 2*k_max ~0.03%.
    (A sharp cut at k_max instead causes ringing that pushes ~15% of pixels below zero.)
    Returns float16 (N, 1, 128, 128), NOT yet standardized, and the fraction of pixels that were not positive."""
    R = 2.0 / kmax
    filt = np.exp(-0.5 * (kgrid256 * R) ** 2)
    out = np.empty((len(idx), 1, 128, 128), dtype=np.float16)
    n_clipped = 0
    for i in range(0, len(idx), CHUNK):
        c = np.asarray(m[idx[i:i + CHUNK]], dtype=np.float64) * scale
        sm = np.fft.ifft2(np.fft.fft2(c) * filt).real
        floor = 1e-3 * c.mean(axis=(1, 2), keepdims=True)  # safety net only: should never trigger
        n_clipped += int((sm < floor).sum())
        sm = np.maximum(sm, floor)
        logm = torch.from_numpy(np.log10(sm) - norm_mean).float()[:, None]      # subtract ~9 before float16
        out[i:i + len(c)] = tnf.avg_pool2d(logm, 2).numpy().astype(np.float16)  # same 2x downsampling
    return out, n_clipped / (len(idx) * 256 * 256)


def linear_stats(d, kmax, kgrid256):
    """Mean and std of the linear-filtered log maps, from 1500 TRAINING maps (smoothing shrinks the
    fluctuations, so the usual std doesn't apply). Seeded per k_max, so every run gets the same values."""
    if kmax not in d.lin_stats:
        rng = np.random.default_rng([SPLIT_SEED, int(round(10 * kmax))])
        sample, _ = linear_filter_log(d.maps, np.sort(rng.choice(d.train_idx, 1500, replace=False)),
                                      kmax, kgrid256, d.norm_mean)
        sample = sample.astype(np.float32)
        d.lin_stats[kmax] = (sample.mean(), sample.std())
    return d.lin_stats[kmax]


def standardize(out, mu, sd):
    for i in range(0, len(out), 1000):
        out[i:i + 1000] = ((out[i:i + 1000].astype(np.float32) - mu) / sd).astype(np.float16)
    return torch.from_numpy(out)


def plot_scales(example):
    """One test map with progressively more small-scale structure removed (log-density filter)."""
    shows = [K_NYQ, 8.0, 4.0, 2.0, 1.0]
    fig, axes = plt.subplots(1, len(shows), figsize=(3.2 * len(shows), 3.4))
    vmin, vmax = np.percentile(example.float().numpy(), [1, 99.5])
    for ax, kmax in zip(axes, shows):
        img = example if kmax == K_NYQ else lowpass(example, kmax)
        ax.imshow(img[0, 0].float().numpy(), cmap="Greys_r", vmin=vmin, vmax=vmax)
        ax.set_title("all scales" if kmax == K_NYQ
                     else f"k_max = {kmax:g} h/Mpc\n(scales > {2 * np.pi / kmax:.1f} Mpc/h)", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, "scales.png")


def plot_filter_comparison(panels, name):
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.6))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img[0, 0].float().numpy(), cmap="Greys_r")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, name)


# ==================================================================================================
# 7. Fisher forecast
# ==================================================================================================
def poly_design(x, deg):
    """All monomials Om^a * s8^b with a + b <= deg, in the centered parameters x = theta - fid."""
    cols, terms = [np.ones(len(x))], [(0, 0)]
    for dg in range(1, deg + 1):
        for a in range(dg, -1, -1):
            cols.append(x[:, 0] ** a * x[:, 1] ** (dg - a))
            terms.append((a, dg - a))
    return np.column_stack(cols), terms


def derivs(F_lh, theta, fid, deg=2):
    """Fit every feature as a polynomial in (Om, s8) over the LH training maps. Because the fit is centered
    on the fiducial, the linear coefficients are exactly d(feature)/d(theta) there. Returns (2, nfeat) and the fit."""
    A, terms = poly_design(theta - fid, deg)
    coef, *_ = np.linalg.lstsq(A, F_lh, rcond=None)
    return coef[[terms.index((1, 0)), terms.index((0, 1))]], A @ coef


def fisher_matrix(dmu, C, n):
    """F_ij = dmu_i^T C^-1 dmu_j. The Hartlap factor corrects the bias of inverting a covariance
    estimated from n samples."""
    C = np.atleast_2d(C)
    hartlap = (n - C.shape[0] - 2) / (n - 1)
    return dmu @ (hartlap * np.linalg.inv(C)) @ dmu.T


def fisher_report(d, pk, kmax, with_mean):
    """Fisher forecast for single maps at the fiducial cosmology of the CV set (0.3, 0.8):
    covariance from the CV maps (pure cosmic variance), derivatives from the LH training simulations."""
    theta_tr = d.labels[d.train_idx]
    near = np.all(np.abs(theta_tr - d.fid) < 0.05, axis=1)    # LH training maps close to the fiducial
    prior_inv = np.diag(1 / (d.y_span / np.sqrt(12)) ** 2)   # Gaussian approximation of the uniform prior
    F_lh = feats(d.log_pk[d.train_idx], d.log_rho[d.train_idx], kmax, with_mean, pk["k_hi"])
    F_cv = feats(d.log_pk_cv, d.log_rho_cv, kmax, with_mean, pk["k_hi"])
    d2, fitted = derivs(F_lh, theta_tr, d.fid, deg=2)
    d3, _ = derivs(F_lh, theta_tr, d.fid, deg=3)
    C_cv = np.cov(F_cv, rowvar=False)
    C_near = np.cov((F_lh - fitted)[near], rowvar=False)     # scatter around the mean, LH sims near fiducial
    Fm = fisher_matrix(d2, C_cv, len(F_cv))
    post = np.linalg.inv(Fm + prior_inv)                      # posterior covariance (linear-Gaussian approximation)
    sig = lambda M: np.sqrt(np.diag(M))
    return {
        "Fisher sigma (CV covariance)":          sig(np.linalg.inv(Fm)),
        "Fisher sigma (LH-near-fid covariance)": sig(np.linalg.inv(fisher_matrix(d2, C_near, near.sum()))),
        "Fisher sigma (cubic derivative fit)":   sig(np.linalg.inv(fisher_matrix(d3, C_cv, len(F_cv)))),
        "expected RMSE (with prior)":            sig(post),
        "optimal-estimator scatter at fiducial": sig(post @ Fm @ post),
    }


# ==================================================================================================
# 8. Final plot
# ==================================================================================================
STYLES = {
    "CNN":                         dict(label="CNN (log-density filter)", color=BLUE, marker="o", ls="-"),
    "CNN (linear filter)":         dict(label="CNN (linear-density filter)", color=GREEN, marker="D", ls="-."),
    "P(k) + mean density":         dict(label="P(k) + mean density", color=ORANGE, marker="s", ls="--"),
    "P(k) only":                   dict(label="P(k) only", color=GRAY, marker="^", ls=":"),
    "Fisher: P(k) + mean density": dict(label="P(k) + mean: Fisher limit", color=ORANGE, marker="", ls="-"),
    "Fisher: P(k) only":           dict(label="P(k) only: Fisher limit", color=GRAY, marker="", ls="-"),
}


def plot_cutoffs(results, errbars, y_span, name):
    """Test RMSE vs. k_max for every model, with bootstrap error bars where available."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for j, (ax, pname) in enumerate(zip(axes, NAMES)):
        for key, st in STYLES.items():
            if key not in results:
                continue
            ks = sorted(results[key])
            ys = [results[key][k][0][j] for k in ks]
            err = [errbars[key][k][j] for k in ks] if key in errbars else None
            ax.errorbar(ks, ys, yerr=err, lw=2, ms=7, capsize=3, elinewidth=1, **st)
        # reference: RMSE of always guessing the middle of the (uniform) prior range = no information at all
        no_info = y_span[j] / np.sqrt(12)
        ax.axhline(no_info, color="0.75", lw=1, zorder=0)
        ax.text(CUTOFFS[0], no_info, " no information", va="bottom", color="0.4", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(CUTOFFS)
        ax.set_xticklabels([f"{k:g}" for k in CUTOFFS[:-1]] + [f"{CUTOFFS[-1]:.0f}\n(all)"])
        ax.minorticks_off()
        ax.set_ylim(0, no_info * 1.15)
        ax.set_xlabel("k_max [h/Mpc]   (only scales larger than 2π/k_max kept)")
        ax.set_ylabel(f"test RMSE of {pname}")
        ax.set_title(pname)
        clean_axes(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, name)


# ==================================================================================================
# 9. Baryon test on hydrodynamic maps
# ==================================================================================================
MODEL_KEYS = ["CNN", "CNN (linear filter)", "P(k) + mean density", "P(k) only"]


def load_cnn(ckpt, device):
    net = CosmoCNN().to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    return net


def kmax_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(CUTOFFS)
    ax.set_xticklabels([f"{k:g}" for k in CUTOFFS[:-1]] + [f"{CUTOFFS[-1]:.0f}\n(all)"])
    ax.minorticks_off()
    ax.set_xlabel("k_max [h/Mpc]   (only scales larger than 2π/k_max kept)")


def hydro_test(d, pk, test_preds, device):
    """Run every N-body-trained model on the hydro twins of the 100 TEST universes (no retraining).
    Only the test universes are used: the networks saw the N-body twins of the training universes.
    Returns hydro predictions hp[model][k_max] (physical units) and the feedback parameters of each map."""
    mh = np.load(MAPS_HYDRO, mmap_mode="r")
    ph = np.loadtxt(PARAMS_HYDRO, comments="#")
    assert mh.shape == d.maps.shape, f"hydro maps {mh.shape} vs N-body {d.maps.shape}"
    assert np.allclose(ph[:, :2], d.params[:, :2]), "cosmologies differ: these are not twins of the N-body sims"
    # Units check: after conversion the mean densities should agree to <1% (baryons move mass, but don't create it)
    ratio = np.array([mh[i].astype(np.float64).mean() * PIX_AREA / d.maps[i].astype(np.float64).mean()
                      for i in d.test_idx[::15]])
    print(f"  mean density, hydro (converted units) / N-body: median {np.median(ratio):.4f}, "
          f"range {ratio.min():.4f} to {ratio.max():.4f}")
    if not 0.95 < np.median(ratio) < 1.05:
        raise ValueError("hydro and N-body maps are not in the same units; check PIX_AREA")

    idx, hp = d.test_idx, {}
    Xh = prepare(mh, idx, d.norm_mean, d.norm_std, scale=PIX_AREA)
    cnn_ckpts = {K_NYQ: HERE / "cosmo_cnn_best.pt", **{k: HERE / f"cosmo_cnn_kmax{k:g}.pt" for k in LOG_CUTS}}
    for kmax, ckpt in cnn_ckpts.items():
        if kmax in test_preds.get("CNN", {}) and ckpt.exists():
            X = Xh if kmax == K_NYQ else lowpass(Xh, kmax)
            hp.setdefault("CNN", {})[kmax] = d.denorm(predict_net(load_cnn(ckpt, device), X, device)[0])
    print("  log-filter CNNs done")
    if "CNN (linear filter)" in test_preds:
        hp["CNN (linear filter)"] = {K_NYQ: hp["CNN"][K_NYQ]}          # same network at k_max = 16
        for kmax in LIN_CUTS:
            ckpt = HERE / f"cosmo_cnn_gausskmax{kmax:g}.pt"
            if kmax in test_preds["CNN (linear filter)"] and ckpt.exists():
                raw, frac = linear_filter_log(mh, idx, kmax, pk["kmag"], d.norm_mean, scale=PIX_AREA)
                X = standardize(raw, *linear_stats(d, kmax, pk["kmag"]))   # SAME standardization as training
                hp["CNN (linear filter)"][kmax] = d.denorm(predict_net(load_cnn(ckpt, device), X, device)[0])
        print("  linear-filter CNNs done")
    lp_h, lr_h = pk_of_maps(mh, pk["W"], idx=idx, scale=PIX_AREA)
    for (label, kmax), f in d.pk_models.items():
        F = feats(lp_h, lr_h, kmax, label == "P(k) + mean density", pk["k_hi"])
        hp.setdefault(label, {})[kmax] = d.denorm(f(F)[0])
    print("  P(k) models done")
    return hp, ph[idx // 15, 2:6]


def hydro_report(d, results, test_preds, hp):
    """Print RMSE on N-body vs. hydro maps, and the SHIFT = prediction(hydro) - prediction(N-body twin).
    The shift compares the same model on the same universe with and without baryons, so the model's own
    errors cancel and only the effect of baryons remains. Error = standard error over the 100 test universes."""
    rmse = lambda p: np.sqrt(np.mean((p - d.truth_test) ** 2, axis=0))
    shifts = {}
    print(f"\n  {'model':22s} {'k_max':>5s} | {'RMSE N-body':>15s} | {'RMSE hydro':>15s} | "
          f"{'shift Om (hydro - N-body)':>26s} | {'shift s8 (hydro - N-body)':>26s}")
    for key in MODEL_KEYS:
        for kmax in sorted(hp.get(key, {})):
            nb, hy = test_preds[key][kmax], hp[key][kmax]
            per_sim = (hy - nb).reshape(-1, 15, 2).mean(1)       # one shift per universe (its 15 maps averaged)
            shift, se = per_sim.mean(0), per_sim.std(0, ddof=1) / np.sqrt(len(per_sim))
            shifts.setdefault(key, {})[kmax] = (shift, se, per_sim)
            r_nb, r_hy = rmse(nb), rmse(hy)
            print(f"  {key:22s} {kmax:5.1f} | {r_nb[0]:.4f}  {r_nb[1]:.4f} | {r_hy[0]:.4f}  {r_hy[1]:.4f} | "
                  f"{shift[0]:+.4f} ± {se[0]:.4f} ({abs(shift[0]) / se[0]:4.1f}σ) | "
                  f"{shift[1]:+.4f} ± {se[1]:.4f} ({abs(shift[1]) / se[1]:4.1f}σ)")
    return shifts


def report_feedback(shifts, feedback):
    """Does the full-resolution CNN's shift grow with feedback strength? Correlation over the 100 test universes,
    against log10 of each feedback parameter (they are sampled uniformly in log)."""
    per_sim = shifts["CNN"][K_NYQ][2]
    fb_sim = np.log10(feedback.reshape(-1, 15, 4)[:, 0])
    print("\n  Full-resolution CNN: correlation of the shift with log10(feedback parameter), 100 test universes")
    print("  (with 100 universes, |r| above ~0.2 is about 2σ; above ~0.3 is clearly real)")
    for j, name in enumerate(NAMES):
        rs = [np.corrcoef(fb_sim[:, a], per_sim[:, j])[0, 1] for a in range(4)]
        print(f"    shift in {name:8s}: " + "   ".join(f"{fb} r = {r:+.2f}" for fb, r in zip(FEEDBACK_NAMES, rs)))
    return fb_sim


def plot_hydro_pred_vs_true(d, nb, hy):
    """Full-resolution CNN, one point per test universe: N-body map vs. hydro map of the same universe."""
    truth = d.truth_test.reshape(-1, 15, 2)[:, 0]
    nb_s, hy_s = nb.reshape(-1, 15, 2).mean(1), hy.reshape(-1, 15, 2).mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for j, (ax, name) in enumerate(zip(axes, NAMES)):
        lo, hi = d.y_lo[j], d.y_hi[j]
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=1, zorder=0)
        ax.scatter(truth[:, j], nb_s[:, j], s=22, facecolors="none", edgecolors=GRAY, label="N-body map")
        ax.scatter(truth[:, j], hy_s[:, j], s=22, color=BLUE, alpha=0.8, label="hydro map (same universe)")
        ax.set_xlabel(f"true {name}")
        ax.set_ylabel(f"predicted {name}")
        ax.set_title(f"{name}: CNN trained on N-body only")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        clean_axes(ax)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "hydro_pred_vs_true.png")


def plot_hydro_shift(shifts):
    """Robustness vs. information: mean shift caused by baryons, as a function of k_max."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for j, (ax, name) in enumerate(zip(axes, NAMES)):
        ax.axhline(0, color="0.75", lw=1, zorder=0)
        for key in MODEL_KEYS:
            if key not in shifts:
                continue
            ks = sorted(shifts[key])
            ax.errorbar(ks, [shifts[key][k][0][j] for k in ks], yerr=[shifts[key][k][1][j] for k in ks],
                        lw=2, ms=7, capsize=3, elinewidth=1, **STYLES[key])
        kmax_axis(ax)
        ax.set_ylabel(f"shift in predicted {name}\n(hydro map − N-body map, same universe)")
        ax.set_title(name)
        clean_axes(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "hydro_shift_vs_kmax.png")


def plot_hydro_rmse(d, results, hp):
    """Test RMSE on hydro maps (bold) next to the same models on N-body maps (faint)."""
    rmse = lambda p: np.sqrt(np.mean((p - d.truth_test) ** 2, axis=0))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for j, (ax, name) in enumerate(zip(axes, NAMES)):
        for key in MODEL_KEYS:
            if key not in hp:
                continue
            ks = sorted(hp[key])
            st = STYLES[key]
            ax.plot(ks, [results[key][k][0][j] for k in ks], color=st["color"], ls=st["ls"], lw=1, alpha=0.35)
            ax.plot(ks, [rmse(hp[key][k])[j] for k in ks], lw=2, ms=7, **st)
        no_info = d.y_span[j] / np.sqrt(12)
        ax.axhline(no_info, color="0.75", lw=1, zorder=0)
        ax.text(CUTOFFS[0], no_info, " no information", va="bottom", color="0.4", fontsize=9)
        kmax_axis(ax)
        ax.set_ylim(0, no_info * 1.35)
        ax.set_ylabel(f"test RMSE of {name}")
        ax.set_title(f"{name}: hydro maps (bold) vs. N-body maps (faint)")
        clean_axes(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "hydro_rmse_vs_kmax.png")


def plot_shift_vs_feedback(shifts, fb_sim):
    per_sim = shifts["CNN"][K_NYQ][2]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey="row")
    for j, name in enumerate(NAMES):
        for a, fb in enumerate(FEEDBACK_NAMES):
            ax = axes[j, a]
            ax.axhline(0, color="0.75", lw=1, zorder=0)
            ax.scatter(10 ** fb_sim[:, a], per_sim[:, j], s=16, color=BLUE, alpha=0.75)
            ax.set_xscale("log")
            r = np.corrcoef(fb_sim[:, a], per_sim[:, j])[0, 1]
            ax.set_title(f"r = {r:+.2f}", fontsize=10)
            if j == 1:
                ax.set_xlabel(fb)
            if a == 0:
                ax.set_ylabel(f"shift in {name}\n(hydro − N-body)")
            clean_axes(ax)
    fig.suptitle("Full-resolution CNN: baryonic shift per test universe vs. feedback strength")
    fig.tight_layout()
    save_fig(fig, "hydro_shift_vs_feedback.png")


# ==================================================================================================
# 10. Train on hydro maps
# ==================================================================================================
def train_on_hydro(d, device):
    """Train a CNN on the hydro maps of the 800 training universes (same split, settings and seed as the
    N-body CNN), then run both CNNs on both kinds of test map. Each network always gets maps preprocessed
    the way it was trained (its own log10 mean/std). Returns predictions for the four (trained on, tested on)
    combinations in physical units, the feedback parameters of each test map, and the hydro maps."""
    mh = np.load(MAPS_HYDRO, mmap_mode="r")
    ph = np.loadtxt(PARAMS_HYDRO, comments="#")
    assert np.allclose(ph[:, :2], d.params[:, :2]), "cosmologies differ: these are not twins of the N-body sims"
    rng = np.random.default_rng([SPLIT_SEED, 10])
    h_mean, h_std = log_stats(mh, np.sort(rng.choice(d.train_idx, 1500, replace=False)), scale=PIX_AREA)
    print(f"  hydro log10(map) mean {h_mean:.3f}, std {h_std:.3f}   (N-body: {d.norm_mean:.3f}, {d.norm_std:.3f})")
    Xtr, Xva = (prepare(mh, i, h_mean, h_std, scale=PIX_AREA) for i in (d.train_idx, d.val_idx))
    net_h, hist = train_cnn(Xtr, d.Y_train, Xva, d.Y_val, HERE / "cosmo_cnn_hydro.pt", device)
    del Xtr, Xva
    if hist:
        plot_training(hist, "training_curve_hydro.png")
    net_n = load_cnn(HERE / "cosmo_cnn_best.pt", device)

    X_h_own = prepare(mh, d.test_idx, h_mean, h_std, scale=PIX_AREA)          # hydro maps, hydro preprocessing
    X_nb_for_h = prepare(d.maps, d.test_idx, h_mean, h_std)                   # N-body maps, hydro preprocessing
    X_h_for_nb = prepare(mh, d.test_idx, d.norm_mean, d.norm_std, scale=PIX_AREA)  # hydro maps, N-body prep.
    raw = {("N-body", "N-body"): predict_net(net_n, d.X_test, device),
           ("N-body", "hydro"):  predict_net(net_n, X_h_for_nb, device),
           ("hydro", "N-body"):  predict_net(net_h, X_nb_for_h, device),
           ("hydro", "hydro"):   predict_net(net_h, X_h_own, device)}
    preds = {k: (d.denorm(m), s * d.y_span) for k, (m, s) in raw.items()}
    return preds, ph[d.test_idx // 15, 2:6], mh


def report_train_test(d, preds):
    """RMSE, mean bias and 1-sigma coverage for every (trained on, tested on) combination, then the paired
    shift (prediction on the hydro map - prediction on the N-body map of the same universe) for each CNN."""
    print(f"\n  {'trained on':>10s} | {'tested on':>9s} | {'RMSE Om':>7s} {'RMSE s8':>7s} | "
          f"{'bias Om':>8s} {'bias s8':>8s} | {'1σ cover Om':>11s} {'s8':>4s}")
    for (tr, te), (p, s) in preds.items():
        rmse, cover = metrics(p, s, d.truth_test)
        bias = (p - d.truth_test).mean(0)
        print(f"  {tr:>10s} | {te:>9s} | {rmse[0]:7.4f} {rmse[1]:7.4f} | {bias[0]:+8.4f} {bias[1]:+8.4f} | "
              f"{100 * cover[0]:10.0f}% {100 * cover[1]:3.0f}%")
    print("\n  shift = prediction on hydro map - prediction on N-body map of the same universe (± standard error)")
    for tr in ["N-body", "hydro"]:
        per_sim = (preds[(tr, "hydro")][0] - preds[(tr, "N-body")][0]).reshape(-1, 15, 2).mean(1)
        shift, se = per_sim.mean(0), per_sim.std(0, ddof=1) / np.sqrt(len(per_sim))
        print(f"    CNN trained on {tr:6s}:  Om {shift[0]:+.4f} ± {se[0]:.4f}   s8 {shift[1]:+.4f} ± {se[1]:.4f}")


def report_feedback_errors(d, preds, feedback):
    """Is the hydro-trained CNN worse for some feedback strengths? Correlation over the 100 test universes of
    its per-universe error (signed, and absolute) with log10 of each feedback parameter."""
    err = (preds[("hydro", "hydro")][0] - d.truth_test).reshape(-1, 15, 2).mean(1)
    fb = np.log10(feedback.reshape(-1, 15, 4)[:, 0])
    print("\n  Hydro-trained CNN on hydro maps: correlation of its per-universe error with log10(feedback)")
    print("  (|r| above ~0.2 is about 2σ with 100 universes)")
    for j, name in enumerate(NAMES):
        signed = [np.corrcoef(fb[:, a], err[:, j])[0, 1] for a in range(4)]
        absval = [np.corrcoef(fb[:, a], np.abs(err[:, j]))[0, 1] for a in range(4)]
        print(f"    {name:8s} error:      " + "   ".join(f"{f} r = {r:+.2f}" for f, r in zip(FEEDBACK_NAMES, signed)))
        print(f"    {name:8s} |error|:    " + "   ".join(f"{f} r = {r:+.2f}" for f, r in zip(FEEDBACK_NAMES, absval)))


def pk_hydro_baseline(d, pk, mh, results):
    """P(k) models trained AND tested on hydro maps, next to the same models trained and tested on N-body maps:
    how much cosmological information does baryonic physics take out of the power spectrum?"""
    lp, lr = load_or_compute_pk(mh, pk, cache=PK_FILE_HYDRO, scale=PIX_AREA)
    F_of = lambda idx, kmax, wm: feats(lp[idx], lr[idx], kmax, wm, pk["k_hi"])
    hydro_rmse = {}
    print(f"\n  {'k_max':>6s} | {'features':20s} | {'N-body: RMSE Om, s8':>20s} | {'hydro: RMSE Om, s8':>20s}")
    for label, with_mean in [("P(k) only", False), ("P(k) + mean density", True)]:
        for kmax in CUTOFFS:
            f = train_mlp(F_of(d.train_idx, kmax, with_mean), d.Y_train, F_of(d.val_idx, kmax, with_mean), d.Y_val)
            r_h, _ = metrics(d.denorm(f(F_of(d.test_idx, kmax, with_mean))[0]), np.nan, d.truth_test)
            hydro_rmse[(label, kmax)] = r_h
            r_n = results[label][kmax][0]
            print(f"  {kmax:6.1f} | {label:20s} | {r_n[0]:9.4f} {r_n[1]:9.4f} | {r_h[0]:9.4f} {r_h[1]:9.4f}")
    return hydro_rmse


def plot_train_test(d, preds, hydro_pk_rmse):
    """Grouped bars: test RMSE for each training set (groups) and test set (bars)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"N-body": GRAY, "hydro": BLUE}
    width = 0.36
    for j, (ax, name) in enumerate(zip(axes, NAMES)):
        for b, te in enumerate(["N-body", "hydro"]):
            vals = [metrics(*preds[(tr, te)], d.truth_test)[0][j] for tr in ["N-body", "hydro"]]
            xs = np.arange(2) + (b - 0.5) * width
            ax.bar(xs, vals, width=width * 0.92, color=colors[te], label=f"tested on {te} maps")
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        no_info = d.y_span[j] / np.sqrt(12)
        ax.axhline(no_info, color="0.75", lw=1, zorder=0)
        ax.text(-0.45, no_info, "no information", va="bottom", color="0.4", fontsize=9)
        pk_ref = hydro_pk_rmse[("P(k) + mean density", K_NYQ)][j]
        ax.axhline(pk_ref, color=ORANGE, lw=1.5, ls="--", zorder=0)
        ax.text(1.45, pk_ref, "best P(k), hydro", va="bottom", ha="right", color=ORANGE, fontsize=9)
        ax.set_xticks(range(2))
        ax.set_xticklabels(["CNN trained on\nN-body maps", "CNN trained on\nhydro maps"])
        ax.set_ylim(0, no_info * 1.15)
        ax.set_ylabel(f"test RMSE of {name}")
        ax.set_title(name)
        clean_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)   # below the panels, clear of the data
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_fig(fig, "train_test_matrix.png")


# ==================================================================================================
# 11. Neural posterior estimation (simulation-based inference)
# ==================================================================================================
# Two stages, trained on DIFFERENT simulations:
#   1. compression: a CNN (same architecture as section 2) trained on sims[:600] squeezes each map into
#      4 numbers, its mean and log sigma for (Omega_m, sigma_8);
#   2. density estimation: a normalizing flow (sbi's masked autoregressive flow) trained on the other 200 training
#      simulations learns the full posterior p(Omega_m, sigma_8 | those 4 numbers).
# The flow isn't told the CNN's error bars are right or Gaussian: it learns from (parameter, summary) pairs
# how wrong the CNN is, in which direction, and how the two errors correlate, and it respects the prior bounds.
# Normalization of the maps reuses section 1's statistics (computed from sims[:800]); that is just one mean and
# one standard deviation of log density, with no labels involved, so it doesn't leak parameter information.

def dihedral(x, i):
    """The i-th (0-7) of the 8 rotations / reflections of a batch of maps."""
    x = torch.rot90(x, i % 4, dims=(2, 3))
    return x.flip(3) if i >= 4 else x


def cnn_summaries(net, X, device, bs=256):
    """Compress each map to 4 numbers: the CNN's (mean, log sigma) for (Omega_m, sigma_8) in normalized units,
    averaged over the 8 orientations of the map. The average removes the small orientation dependence of the
    CNN; training and test maps get exactly the same treatment, which is all the NPE needs."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs].to(device).float()
            acc = 0.0
            for t in range(8):
                m, log_var = net(dihedral(xb, t))
                acc = acc + torch.cat([m, 0.5 * log_var], dim=1)
            out.append((acc / 8).cpu())
    return torch.cat(out)


def train_npe(theta_tr, s_tr, theta_va, s_va, seed=0, max_epochs=2000, patience=50):
    """Train a conditional neural spline flow q(theta | s) by maximum likelihood, with early stopping on
    held-out SIMULATIONS (sbi's built-in validation split picks random samples, which would put maps of the
    same universe on both sides). Returns (flow, best validation loss, epochs run)."""
    from sbi.neural_nets.net_builders import build_maf, build_nsf
    torch.manual_seed(seed)
    build = {"maf": build_maf, "nsf": build_nsf}[NPE_FLOW]
    flow = build(theta_tr, s_tr, hidden_features=NPE_HIDDEN, num_transforms=NPE_TRANSFORMS)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    best, best_state, wait = np.inf, None, 0
    for epoch in range(max_epochs):
        flow.train()
        order = torch.randperm(len(theta_tr))
        for i in range(0, len(order), 256):
            b = order[i:i + 256]
            loss = flow.loss(theta_tr[b], s_tr[b]).mean()      # = -log q(theta | s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        flow.eval()
        with torch.no_grad():
            vl = flow.loss(theta_va, s_va).mean().item()
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(flow.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    flow.load_state_dict(best_state)
    return flow, best, epoch + 1


def make_posterior(flow):
    """Wrap the flow with the box prior: samples outside the LH prior are rejected (the flow itself lives on
    the whole plane), so the posterior is truncated at the edges exactly like the training set."""
    from sbi.inference.posteriors import DirectPosterior
    from sbi.utils import BoxUniform
    prior = BoxUniform(torch.tensor(PRIOR_LO, dtype=torch.float32), torch.tensor(PRIOR_HI, dtype=torch.float32))
    return DirectPosterior(flow, prior)


def posterior_draws(post, s, theta_true, n=NPE_SAMPLES):
    """Posterior samples for every map, plus the rank statistics used by the calibration tests.
    hpd_rank: smallest highest-posterior-density credibility level that contains the truth (uniform in [0,1]
              if calibrated); marg_rank: fraction of samples below the truth, per parameter (SBC)."""
    torch.manual_seed(1)
    samples = post.sample_batched((n,), x=s, show_progress_bars=False)          # (n, N_maps, 2)
    # the normalizing constant is the same for every sample of one map, so it cancels in the ranks
    lp_s = post.log_prob_batched(samples, x=s, norm_posterior=False)            # (n, N_maps)
    lp_t = post.log_prob_batched(theta_true[None], x=s, norm_posterior=False)   # (1, N_maps)
    samples = samples.numpy()
    t = theta_true.numpy()
    return dict(samples=samples,
                hpd_rank=(lp_s > lp_t).float().mean(0).numpy(),
                marg_rank=(samples < t[None]).mean(0))


def tarp_values(samples, truth, seed=2):
    """TARP (Lemos et al. 2023): for each map pick a random reference point in the prior, and record the
    fraction of samples closer to it than the truth is. Calibrated posteriors give uniform values.
    Distances are measured in units of the prior width, so both parameters count equally."""
    rng = np.random.default_rng(seed)
    span = PRIOR_HI - PRIOR_LO
    ref = rng.uniform(PRIOR_LO, PRIOR_HI, size=(samples.shape[1], 2))
    d_s = np.linalg.norm((samples - ref[None]) / span, axis=-1)                # (n, N_maps)
    d_t = np.linalg.norm((truth - ref) / span, axis=-1)                        # (N_maps,)
    return (d_s < d_t[None]).mean(0)


def ecp_curve(ranks, alphas):
    """Expected coverage: fraction of maps whose truth lies inside the alpha credible region."""
    return (ranks[:, None] <= alphas[None]).mean(0)


def ecp_band(ranks, alphas, n_boot=500, seed=3):
    """95% band of the coverage curve from resampling whole test SIMULATIONS (15 maps each)."""
    rng = np.random.default_rng(seed)
    per_sim = ranks.reshape(-1, 15)
    rows = rng.integers(0, len(per_sim), size=(n_boot, len(per_sim)))
    curves = np.stack([ecp_curve(per_sim[r].ravel(), alphas) for r in rows])
    return np.percentile(curves, [2.5, 97.5], axis=0)


def gaussian_hpd_rank(mean, sig, truth):
    """The same HPD rank for the CNN's own answer (independent Gaussians, no prior bounds): the truth sits
    on the ellipse with chi^2 = z1^2 + z2^2, which encloses probability 1 - exp(-chi^2 / 2)."""
    chi2 = (((truth - mean) / sig) ** 2).sum(1)
    return 1 - np.exp(-chi2 / 2)


def degeneracy_stats(samples):
    """Per map: correlation of (Omega_m, sigma_8) in the posterior, and the direction of the long axis of the
    posterior in log space, written as the exponent alpha in sigma_8 * Omega_m^alpha = const.
    (Weak lensing finds alpha ~ 0.5, the usual S_8 = sigma_8 sqrt(Omega_m / 0.3).)
    A posterior can be long in Omega_m just because Omega_m is measured worse; alpha only describes a
    degeneracy when the two parameters are clearly correlated, so it is reported only for |rho| > 0.5."""
    rho, alpha = [], []
    for k in range(samples.shape[1]):
        s = samples[:, k]
        rho.append(np.corrcoef(s[:, 0], s[:, 1])[0, 1])
        ev, evec = np.linalg.eigh(np.cov(np.log(s).T))
        v = evec[:, 1]                                   # eigenvector of the largest eigenvalue
        alpha.append(-v[1] / v[0])                       # d log s8 / d log Om = -alpha along the long axis
    return np.array(rho), np.array(alpha)


def frac_std_of_combination(samples, a):
    """Median over maps of the fractional posterior std of S = sigma_8 (Omega_m / 0.3)^a."""
    q = samples[..., 1] * (samples[..., 0] / 0.3) ** a
    return np.median(q.std(0) / q.mean(0))


def hpd_contours(ax, s, color, levels=(0.68, 0.95), bins=60):
    """68% / 95% highest-density contours of 2D samples (smoothed histogram)."""
    from scipy.ndimage import gaussian_filter
    H, xe, ye = np.histogram2d(s[:, 0], s[:, 1], bins=bins,
                               range=[[PRIOR_LO[0], PRIOR_HI[0]], [PRIOR_LO[1], PRIOR_HI[1]]])
    H = gaussian_filter(H, 1.0)
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    thr = sorted(flat[np.searchsorted(cum, lv)] for lv in levels)        # 95% (lower) first
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    ax.contour(xc, yc, H.T, levels=thr, colors=color, linewidths=[1, 2])


def npe_compressor(d, device):
    """Section 11 stage 1: the compressor CNN on the first 600 training simulations only."""
    n_cnn = N_CNN_SIMS * 15
    net, hist = train_cnn(d.X_train[:n_cnn], d.Y_train[:n_cnn], d.X_val, d.Y_val,
                          HERE / "cosmo_cnn_npe_compressor.pt", device)
    if hist:
        plot_training(hist, "training_curve_npe_compressor.png")
    return net


def npe_datasets(d, net, device):
    """Summaries and parameters for the NPE training, NPE early-stopping and test maps.
    Training: sims[600:770], plus the CNN-validation sims[800:900] if NPE_USE_CNN_VAL;
    early stopping: sims[770:800]; test: sims[900:] (as everywhere else)."""
    n_cnn, n_tr = N_CNN_SIMS * 15, (800 - N_CNN_SIMS - N_NPE_VAL_SIMS) * 15
    t0 = time.time()
    s_tr = cnn_summaries(net, d.X_train[n_cnn:n_cnn + n_tr], device)
    s_va = cnn_summaries(net, d.X_train[n_cnn + n_tr:], device)
    s_te = cnn_summaries(net, d.X_test, device)
    idx_tr, idx_va = d.train_idx[n_cnn:n_cnn + n_tr], d.train_idx[n_cnn + n_tr:]
    if NPE_USE_CNN_VAL:
        s_tr = torch.cat([s_tr, cnn_summaries(net, d.X_val, device)])
        idx_tr = np.concatenate([idx_tr, d.val_idx])
    lab = lambda idx: torch.tensor(d.labels[idx], dtype=torch.float32)
    print(f"  CNN summaries of {len(s_tr) + len(s_va) + len(s_te)} maps (8 orientations each) in {time.time() - t0:.0f}s")
    sims = lambda idx: set(idx // 15)
    assert sims(idx_tr).isdisjoint(sims(idx_va)) and sims(idx_tr).isdisjoint(sims(d.test_idx))
    assert sims(d.train_idx[:n_cnn]).isdisjoint(sims(idx_tr) | sims(idx_va))
    assert np.all(d.params[:, :2] >= PRIOR_LO) and np.all(d.params[:, :2] <= PRIOR_HI)
    return dict(th_tr=lab(idx_tr), s_tr=s_tr, th_va=lab(idx_va), s_va=s_va,
                th_te=torch.tensor(d.truth_test, dtype=torch.float32), s_te=s_te)


def npe_report_point(d, D, draws, cnn_main_pred):
    """Point estimates and simple error bars from the posterior, next to the CNNs."""
    samples, truth = draws["samples"], D["th_te"].numpy()
    post_mean, post_std = samples.mean(0), samples.std(0)
    comp_mean = d.denorm(D["s_te"][:, :2].numpy())
    comp_sig = np.exp(D["s_te"][:, 2:].numpy()) * d.y_span
    lo68, hi68 = np.percentile(samples, [16, 84], axis=0)
    rmse = lambda p: np.sqrt(np.mean((p - truth) ** 2, axis=0))
    print(f"  {'test set (1500 maps)':36s} | RMSE Om  RMSE s8 | truth inside 68% interval: Om   s8")
    print(f"  {'section-2 CNN (800 sims)':36s} | {rmse(cnn_main_pred)[0]:.4f}   {rmse(cnn_main_pred)[1]:.4f}  |")
    cov_c = np.mean(np.abs(comp_mean - truth) < comp_sig, axis=0)
    print(f"  {'compressor CNN (600 sims), mean±sig':36s} | {rmse(comp_mean)[0]:.4f}   {rmse(comp_mean)[1]:.4f}  |"
          f"                       {100 * cov_c[0]:3.0f}%  {100 * cov_c[1]:3.0f}%")
    cov_p = np.mean((truth > lo68) & (truth < hi68), axis=0)
    print(f"  {'NPE posterior mean, 16-84% interval':36s} | {rmse(post_mean)[0]:.4f}   {rmse(post_mean)[1]:.4f}  |"
          f"                       {100 * cov_p[0]:3.0f}%  {100 * cov_p[1]:3.0f}%")
    print(f"  median posterior std: Om {np.median(post_std[:, 0]):.4f}, s8 {np.median(post_std[:, 1]):.4f}   "
          f"(compressor sigma: Om {np.median(comp_sig[:, 0]):.4f}, s8 {np.median(comp_sig[:, 1]):.4f})")

    # Edges of the prior: does the posterior stay calibrated where the point estimates are pulled inward?
    print("  by bin of the true value: bias of the posterior mean | truth inside 68% interval (NPE vs compressor)")
    for j, name in enumerate(NAMES):
        edges = np.linspace(PRIOR_LO[j], PRIOR_HI[j], 6)
        cells = []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (truth[:, j] >= a) & (truth[:, j] <= b)
            inside_p = np.mean((truth[sel, j] > lo68[sel, j]) & (truth[sel, j] < hi68[sel, j]))
            inside_c = np.mean(np.abs(comp_mean[sel, j] - truth[sel, j]) < comp_sig[sel, j])
            cells.append(f"{a:.2f}-{b:.2f}: {post_mean[sel, j].mean() - truth[sel, j].mean():+.3f} | "
                         f"{100 * inside_p:.0f}% vs {100 * inside_c:.0f}%")
        print(f"    {name}:  " + ";  ".join(cells))
    return comp_mean, comp_sig


def npe_calibration(d, D, draws, comp_mean, comp_sig):
    """Coverage tests over the 100 test simulations; plot and return the summary numbers."""
    alphas = np.linspace(0, 1, 101)
    truth = D["th_te"].numpy()
    tests = {"NPE posterior (HPD)": draws["hpd_rank"],
             "CNN Gaussian error bars": gaussian_hpd_rank(comp_mean, comp_sig, truth)}
    tarp = tarp_values(draws["samples"], truth)
    print("  expected coverage (fraction of truths inside the credible region; calibrated = nominal level):")
    print(f"    {'':26s}  " + "  ".join(f"{int(100 * a):3d}%" for a in (0.5, 0.68, 0.9, 0.95)))
    for name, r in list(tests.items()) + [("NPE posterior (TARP)", tarp)]:
        e = ecp_curve(r, np.array([0.5, 0.68, 0.9, 0.95]))
        dev = np.abs(ecp_curve(r, alphas) - alphas).max()
        print(f"    {name:26s}  " + "  ".join(f"{100 * x:3.0f}%" for x in e) + f"   max |coverage - level| {dev:.3f}")
    for j, name in enumerate(NAMES):
        h, _ = np.histogram(draws["marg_rank"][:, j], bins=10, range=(0, 1))
        print(f"    SBC rank histogram {name} (10 bins, flat = calibrated, 150 per bin expected): {h.tolist()}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for (name, r), c in zip(tests.items(), [BLUE, ORANGE]):
        band = ecp_band(r, alphas)
        ax.fill_between(alphas, band[0], band[1], color=c, alpha=0.2, lw=0)
        ax.plot(alphas, ecp_curve(r, alphas), color=c, lw=2, label=name)
    ax.set_title("Coverage of highest-density regions")
    ax = axes[1]
    band = ecp_band(tarp, alphas)
    ax.fill_between(alphas, band[0], band[1], color=BLUE, alpha=0.2, lw=0)
    ax.plot(alphas, ecp_curve(tarp, alphas), color=BLUE, lw=2, label="NPE posterior (TARP)")
    ax.set_title("TARP coverage (random reference points)")
    for ax in axes[:2]:
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="perfectly calibrated", zorder=0)
        ax.set_xlabel("credibility level")
        ax.set_ylabel("fraction of test maps covered")
        ax.text(0.97, 0.05, "above the line: too wide\nbelow the line: overconfident",
                ha="right", va="bottom", fontsize=8, color=GRAY, transform=ax.transAxes)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.set_aspect("equal")
        clean_axes(ax)
    ax = axes[2]
    for j, (name, c) in enumerate(zip(NAMES, [BLUE, GREEN])):
        ax.hist(draws["marg_rank"][:, j], bins=20, range=(0, 1), histtype="step", lw=2, color=c, label=name)
    n_per = len(truth) / 20
    ax.axhline(n_per, color=GRAY, lw=1, ls="--", label="uniform (calibrated)")
    ax.axhspan(n_per - 2 * np.sqrt(n_per), n_per + 2 * np.sqrt(n_per), color=GRAY, alpha=0.12, lw=0)
    ax.set_xlabel("rank of the truth among posterior samples")
    ax.set_ylabel("number of test maps")
    ax.set_title("SBC rank histograms (one per parameter)")
    ax.text(0.5, -0.24, "∪ shape: overconfident   ∩ shape: too wide   tilted: biased",
            ha="center", fontsize=8, color=GRAY, transform=ax.transAxes)
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    clean_axes(ax)
    fig.suptitle("Calibration of the NPE posteriors on 100 held-out simulations (bands: 95%, resampling simulations)")
    fig.tight_layout()
    save_fig(fig, "npe_calibration.png")


def npe_convergence(D, flows_full):
    """Convergence of the NPE: (a) with the number of training simulations, (b) between retrainings with
    different seeds. If the test log-probability has stopped improving with more simulations, the posterior is
    limited by the information in the summaries, not by too little NPE training data."""
    n_tr_sims = len(D["th_tr"]) // 15
    th_te, s_te = D["th_te"], D["s_te"]
    rows = []
    print(f"  {'NPE training sims':>18s} | {'seed':>4s} | {'epochs':>6s} | mean log q(truth) on test | coverage error (HPD)")
    for frac in NPE_CONV_FRACS:
        n = int(round(frac * n_tr_sims)) * 15
        for seed in range(NPE_SEEDS):
            if frac == 1.0:
                flow, ep = flows_full[seed]
            else:
                flow, _, ep = train_npe(D["th_tr"][:n], D["s_tr"][:n], D["th_va"], D["s_va"], seed=seed)
            with torch.no_grad():
                lq = -flow.loss(th_te, s_te).numpy()
            r = posterior_draws(make_posterior(flow), s_te, th_te, n=500)["hpd_rank"]
            alphas = np.linspace(0, 1, 101)
            dev = np.abs(ecp_curve(r, alphas) - alphas).max()
            rows.append((n // 15, seed, lq.mean(), lq.reshape(-1, 15).mean(1).std() / np.sqrt(len(lq) // 15), dev))
            print(f"  {n // 15:18d} | {seed:4d} | {ep:6d} | {lq.mean():25.3f} | {dev:.3f}", flush=True)
    rows = np.array(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, col, ylab, title in [(axes[0], 2, "mean log q(true parameters | map)\non test maps (higher = better)",
                                  "Does more NPE training data help?"),
                                 (axes[1], 4, "max |coverage − credibility level|",
                                  "Calibration error vs. training size")]:
        ns = np.unique(rows[:, 0])
        ax.scatter(rows[:, 0], rows[:, col], s=36, color=BLUE, alpha=0.6, label="one seed", zorder=3)
        ax.plot(ns, [rows[rows[:, 0] == n, col].mean() for n in ns], color=BLUE, lw=2, label="mean over seeds")
        ax.set_xlabel("simulations in the NPE training set (15 maps each)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xticks(ns)
        ax.legend(frameon=False, fontsize=9)
        clean_axes(ax)
    fig.tight_layout()
    save_fig(fig, "npe_convergence.png")


def npe_seed_stability(D, flows_full, draws0):
    """How much do posterior means and widths move between NPE retrainings, compared to the posterior width?"""
    s_te, th_te = D["s_te"], D["th_te"]
    m0, sd0 = draws0["samples"].mean(0), draws0["samples"].std(0)
    for seed in range(1, len(flows_full)):
        smp = posterior_draws(make_posterior(flows_full[seed][0]), s_te, th_te, n=1000)["samples"]
        dm = np.median(np.abs(smp.mean(0) - m0) / sd0, axis=0)
        dw = np.median(np.abs(smp.std(0) / sd0 - 1), axis=0)
        print(f"  seed {seed} vs seed 0: median |shift of posterior mean| = {dm[0]:.2f} / {dm[1]:.2f} posterior std "
              f"(Om / s8);  median change of width {100 * dw[0]:.0f}% / {100 * dw[1]:.0f}%")


def npe_degeneracy(d, D, draws, comp_mean):
    """The Omega_m - sigma_8 degeneracy inside single-map posteriors, and an example plot."""
    samples, truth = draws["samples"], D["th_te"].numpy()
    rho, alpha = degeneracy_stats(samples)
    elong = np.abs(rho) > 0.5
    print(f"  posterior correlation of Omega_m and sigma_8, per map: median {np.median(rho):+.2f} "
          f"(16-84%: {np.percentile(rho, 16):+.2f} to {np.percentile(rho, 84):+.2f})")
    print(f"  {100 * elong.mean():.0f}% of posteriors are strongly correlated (|rho| > 0.5)")
    if elong.any():
        print(f"  their long axis: sigma_8 * Omega_m^alpha = const with median alpha = {np.median(alpha[elong]):.2f} "
              f"(16-84%: {np.percentile(alpha[elong], 16):.2f} to {np.percentile(alpha[elong], 84):.2f}); "
              "weak lensing: ~0.5")
    for j, name in enumerate(NAMES):
        edges = np.linspace(PRIOR_LO[j], PRIOR_HI[j], 4)
        cells = [f"{a:.2f}-{b:.2f}: {np.median(rho[(truth[:, j] >= a) & (truth[:, j] <= b)]):+.2f}"
                 for a, b in zip(edges[:-1], edges[1:])]
        print(f"    median correlation by true {name}:  " + "  ".join(cells))
    # For contrast: across maps, the errors of the CNN point estimates correlate like this
    err = comp_mean - truth
    print(f"  (correlation of the compressor's point-estimate ERRORS across maps: {np.corrcoef(err.T)[0, 1]:+.2f};"
          " this mixes the degeneracy with shrinkage toward the prior centre, so it needn't match)")

    # How much better is the best-measured combination than either parameter alone?
    a_grid = np.linspace(-1.0, 1.5, 51)
    a_best = a_grid[np.argmin([frac_std_of_combination(samples, a) for a in a_grid])]
    print("  median fractional posterior std (std / mean) of each parameter and of S = sigma_8 (Omega_m/0.3)^a:")
    print(f"    {'Omega_m':34s} {100 * np.median(samples[..., 0].std(0) / samples[..., 0].mean(0)):.1f}%")
    for a, label in [(0.0, "sigma_8"), (0.5, "a = 0.5 (lensing S_8)"),
                     (a_best, f"a = {a_best:.2f} (best-measured combination)")]:
        print(f"    {label:34s} {100 * frac_std_of_combination(samples, a):.1f}%")
    print("    (if the best a is ~0 and sigma_8 alone is as tight as the best combination, there is no real degeneracy)")

    # Figure: posteriors of 9 test maps spread over the prior, and the distribution of the degeneracy direction
    per_sim_truth = truth.reshape(-1, 15, 2)[:, 0]
    grid = [(om, s8) for s8 in (0.66, 0.8, 0.94) for om in (0.15, 0.3, 0.45)]
    span = PRIOR_HI - PRIOR_LO
    picks = []
    for g in grid:
        dist = np.linalg.norm((per_sim_truth - g) / span, axis=1)
        dist[[p // 15 for p in picks]] = np.inf
        picks.append(int(np.argmin(dist)) * 15)          # first projection of the nearest test simulation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    om = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 200)
    for k, p in enumerate(picks):
        hpd_contours(ax, samples[:, p], BLUE)
        t = truth[p]
        S = t[1] * (t[0] / 0.3) ** 0.5
        ax.plot(om, S / np.sqrt(om / 0.3), color=GRAY, lw=0.8, ls=":", zorder=0,
                label="σ_8 (Ω_m/0.3)^0.5 = const through truth" if k == 0 else None)
        ax.scatter(*t, marker="*", s=110, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=4,
                   label="truth" if k == 0 else None)
    ax.plot([], [], color=BLUE, lw=2, label="NPE posterior, 68% / 95%")
    ax.set_xlim(PRIOR_LO[0], PRIOR_HI[0])
    ax.set_ylim(PRIOR_LO[1], PRIOR_HI[1])
    ax.set_xlabel("Ω_m")
    ax.set_ylabel("σ_8")
    ax.set_title("Posteriors from single test maps (whole prior box)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    clean_axes(ax)
    ax = axes[1]
    # one dot per test simulation: the median correlation over its 15 maps (they share the same truth)
    sc = ax.scatter(per_sim_truth[:, 0], per_sim_truth[:, 1], c=np.median(rho.reshape(-1, 15), axis=1),
                    cmap="RdBu_r", vmin=-1, vmax=1, s=40, edgecolor="0.4", linewidth=0.4)
    fig.colorbar(sc, ax=ax, label="posterior correlation of Ω_m and σ_8 (median over a simulation's 15 maps)")
    ax.set_xlim(PRIOR_LO[0], PRIOR_HI[0])
    ax.set_ylim(PRIOR_LO[1], PRIOR_HI[1])
    ax.set_xlabel("true Ω_m")
    ax.set_ylabel("true σ_8")
    title = f"Degeneracy across parameter space\n(median correlation {np.median(rho):+.2f}"
    title += f", best-measured σ_8 Ω_m^{a_best:.2f})"
    ax.set_title(title)
    clean_axes(ax)
    fig.tight_layout()
    save_fig(fig, "npe_degeneracy.png")


def npe_cv_test(d, net, flow, device):
    """The 27 CV simulations all have Omega_m = 0.3, sigma_8 = 0.8; only their random initial conditions differ.
    Any correlation between the Omega_m and sigma_8 estimates across these maps therefore comes from cosmic
    variance alone. Hypothesis tested: a slice that happens to be overdense pushes BOTH estimates up."""
    s_cv = cnn_summaries(net, d.X_cv, device)
    th_cv = torch.tensor(np.tile(d.fid, (len(s_cv), 1)), dtype=torch.float32)
    draws = posterior_draws(make_posterior(flow), s_cv, th_cv)
    smp = draws["samples"]
    post_mean = smp.mean(0)
    comp_mean = d.denorm(s_cv[:, :2].numpy())
    # log of each map's mean density relative to the average CV map: how over/underdense the slice is
    # (log, because a few slices containing massive halos are several times denser than average)
    rho = np.concatenate([np.asarray(d.maps_cv[i:i + CHUNK], dtype=np.float64).mean(axis=(1, 2))
                          for i in range(0, len(d.maps_cv), CHUNK)])
    delta = np.log(rho / rho.mean())
    n_sim = len(s_cv) // 15

    def corr_boot(a, b, n_boot=1000, seed=4):
        """Correlation and its std from resampling whole CV simulations."""
        rng = np.random.default_rng(seed)
        rows = (rng.integers(0, n_sim, size=(n_boot, n_sim))[:, :, None] * 15 + np.arange(15)).reshape(n_boot, -1)
        bs = [np.corrcoef(a[r], b[r])[0, 1] for r in rows]
        return np.corrcoef(a, b)[0, 1], np.std(bs)

    print(f"  {len(s_cv)} CV maps ({n_sim} simulations x 15) at Omega_m = {d.fid[0]:.2f}, sigma_8 = {d.fid[1]:.2f}")
    for label, est in [("compressor CNN", comp_mean), ("NPE posterior mean", post_mean)]:
        bias = est.mean(0) - d.fid
        r, e = corr_boot(est[:, 0], est[:, 1])
        print(f"  {label:20s}: mean bias Om {bias[0]:+.4f} s8 {bias[1]:+.4f} | scatter Om {est[:, 0].std():.4f} "
              f"s8 {est[:, 1].std():.4f} | correlation of the Om and s8 estimates across maps {r:+.2f} ± {e:.2f}")
    rho_post = np.array([np.corrcoef(smp[:, k, 0], smp[:, k, 1])[0, 1] for k in range(smp.shape[1])])
    print(f"  median correlation INSIDE the single-map posteriors: {np.median(rho_post):+.2f}  (the NPE's own "
          "claim; it should match the scatter correlation above if the posteriors are right)")
    print(f"  log slice overdensity ln(mean density / CV average): std {delta.std():.3f}")
    for j, name in enumerate(NAMES):
        r, e = corr_boot(delta, post_mean[:, j])
        slope = np.polyfit(delta, post_mean[:, j], 1)[0]
        print(f"    correlation of slice overdensity with the {name} estimate: {r:+.2f} ± {e:.2f} "
              f"(slope {slope:+.3f} per unit of ln overdensity)")
    # with the overdensity removed, does the correlation between the two estimates go away?
    res = np.stack([post_mean[:, j] - np.polyval(np.polyfit(delta, post_mean[:, j], 1), delta) for j in range(2)], 1)
    r, e = corr_boot(res[:, 0], res[:, 1])
    print(f"    correlation of the two estimates after removing the overdensity trend: {r:+.2f} ± {e:.2f}")
    lo95 = np.mean(draws["hpd_rank"] <= 0.68), np.mean(draws["hpd_rank"] <= 0.95)
    print(f"  truth (0.3, 0.8) inside the 68% / 95% posterior region: {100 * lo95[0]:.0f}% / {100 * lo95[1]:.0f}% of CV maps")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    vmax = np.abs(delta).max()
    sc = ax.scatter(post_mean[:, 0], post_mean[:, 1], c=delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=16,
                    edgecolor="0.4", linewidth=0.3)
    fig.colorbar(sc, ax=ax, label="ln(slice mean density / CV average)")
    ax.scatter(*d.fid, marker="*", s=200, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=4, label="truth")
    ax.set_xlabel("NPE posterior mean Ω_m")
    ax.set_ylabel("NPE posterior mean σ_8")
    ax.set_title("405 CV maps, all at the same cosmology")
    ax.legend(frameon=False, loc="upper left")
    clean_axes(ax)
    for j, (ax, name, c) in enumerate(zip(axes[1:], ["Ω_m", "σ_8"], [BLUE, GREEN])):
        ax.scatter(delta, post_mean[:, j] - d.fid[j], s=12, color=c, alpha=0.6)
        xx = np.linspace(delta.min(), delta.max(), 2)
        ax.plot(xx, np.polyval(np.polyfit(delta, post_mean[:, j] - d.fid[j], 1), xx), color="0.2", lw=2,
                label="linear fit")
        ax.axhline(0, color=GRAY, lw=1, ls="--", zorder=0)
        ax.set_xlabel("ln(slice mean density / CV average)")
        ax.set_ylabel(f"posterior mean − true {name}")
        ax.set_title(f"{name} estimate vs. how dense the slice is")
        ax.legend(frameon=False, loc="upper left")
        clean_axes(ax)
    fig.tight_layout()
    save_fig(fig, "npe_cv_test.png")


def run_npe(d, device, cnn_main_pred):
    import warnings
    warnings.filterwarnings("ignore", message=".*triangular_solve is deprecated.*")   # inside nflows; harmless
    n_tr_sims = 800 - N_CNN_SIMS - N_NPE_VAL_SIMS + (100 if NPE_USE_CNN_VAL else 0)
    print(f"split: compressor CNN on {N_CNN_SIMS} sims | NPE on {n_tr_sims} sims (+{N_NPE_VAL_SIMS} for early "
          "stopping)" + (", including the 100 CNN-validation sims" if NPE_USE_CNN_VAL else "")
          + " | test 100 sims")
    print("Stage 1: compressor CNN")
    net = npe_compressor(d, device)
    D = npe_datasets(d, net, device)
    n_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, n_threads))        # the flows are tiny; many threads only add overhead

    print(f"Stage 2: neural posterior estimator ({NPE_FLOW.upper()} flow, {NPE_SEEDS} seeds)")
    flows_full = []
    for seed in range(NPE_SEEDS):
        t0 = time.time()
        flow, vl, ep = train_npe(D["th_tr"], D["s_tr"], D["th_va"], D["s_va"], seed=seed)
        flows_full.append((flow, ep))
        print(f"  seed {seed}: {ep} epochs, best early-stopping loss {vl:.3f}, {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    draws = posterior_draws(make_posterior(flows_full[0][0]), D["s_te"], D["th_te"])
    print(f"  {NPE_SAMPLES} posterior samples for each of the {len(D['s_te'])} test maps in {time.time() - t0:.0f}s")

    print("\nPoint estimates and 68% intervals")
    comp_mean, comp_sig = npe_report_point(d, D, draws, cnn_main_pred)
    print("\nCalibration (coverage tests over the test simulations)")
    npe_calibration(d, D, draws, comp_mean, comp_sig)
    print("\nConvergence with the size of the NPE training set and between seeds")
    npe_convergence(D, flows_full)
    npe_seed_stability(D, flows_full, draws)
    print("\nOmega_m - sigma_8 degeneracy")
    npe_degeneracy(d, D, draws, comp_mean)
    print("\nCV test: correlations from cosmic variance alone (27 simulations at one cosmology)")
    npe_cv_test(d, net, flows_full[0][0], device)
    torch.set_num_threads(n_threads)


# ==================================================================================================
# MAIN
# ==================================================================================================
def main():
    t_start = time.time()
    sys.stdout.reconfigure(encoding="utf-8")   # Windows: allow σ, ± etc. when the output goes to a log file
    parser = argparse.ArgumentParser(description="CNN cosmology from CAMELS maps (see the top of this file).")
    parser.add_argument("--sections", type=int, nargs="+", metavar="N",
                        help="run only these optional sections (4-11); sections 1-3 always run")
    args, _ = parser.parse_known_args()
    want = lambda n: args.sections is None or n in args.sections
    if args.sections:
        print("running sections 1-3 and", sorted(args.sections))
    torch.set_num_threads(os.cpu_count())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    results, test_preds = {}, {}     # results[model][k_max] = (RMSE, coverage); test_preds = test predictions

    # ---------------------------------------------------------------------------------------------
    section("1. Data, split and preprocessing")
    d = load_data(device)

    # ---------------------------------------------------------------------------------------------
    section("2. CNN on the full-resolution maps")
    net, hist = train_cnn(d.X_train, d.Y_train, d.X_val, d.Y_val, HERE / "cosmo_cnn_best.pt", device)
    if hist:
        plot_training(hist, "training_curve.png")
    mean_n, sig_n = predict_net(net, d.X_test, device)
    print("Test set (100 held-out simulations):")
    evaluate_main_cnn(d, d.denorm(mean_n), sig_n * d.y_span)
    record(results, test_preds, "CNN", K_NYQ, d, mean_n, sig_n)

    # CV set: the scatter shows how much cosmic variance alone moves the estimate; the mean shows any bias
    cv_mean, cv_sig = predict_net(net, d.X_cv, device)
    cv_mean, cv_sig = d.denorm(cv_mean), cv_sig * d.y_span
    print("CV set (27 simulations at Omega_m=0.3, sigma_8=0.8):")
    for j, name in enumerate(NAMES):
        print(f"  {name}: truth {d.params_cv[0, j]:.3f} | mean prediction {cv_mean[:, j].mean():.4f} "
              f"| scatter between maps {cv_mean[:, j].std():.4f} | mean predicted sigma {cv_sig[:, j].mean():.4f}")

    # ---------------------------------------------------------------------------------------------
    section("3. Power-spectrum baseline")
    pk = pk_binning()
    d.log_pk, d.log_rho = load_or_compute_pk(d.maps, pk)
    print(f"  {len(pk['k_mid'])} k-bins from {pk['k_mid'][0]:.2f} to {pk['k_mid'][-1]:.1f} h/Mpc")
    # The mean density of a map tracks Omega_m, but each map is a thin slice, so it's a noisy clue
    print(f"  correlation of log10(mean map density) with Omega_m: "
          f"{np.corrcoef(d.log_rho, d.labels[:, 0])[0, 1]:.4f}")
    plot_pk(d, pk)

    F_of = lambda idx, kmax, wm: feats(d.log_pk[idx], d.log_rho[idx], kmax, wm, pk["k_hi"])
    for label, with_mean in [("P(k) only", False), ("P(k) + mean density", True)]:
        for kmax in CUTOFFS:
            f = train_mlp(F_of(d.train_idx, kmax, with_mean), d.Y_train, F_of(d.val_idx, kmax, with_mean), d.Y_val)
            record(results, test_preds, label, kmax, d, *f(F_of(d.test_idx, kmax, with_mean)))
            d.pk_models[(label, kmax)] = f
        print(f"  trained MLPs: {label}")

    print(f"\n  {'test set, all scales':22s} | {'RMSE Om':>8s} {'RMSE s8':>8s} | {'1σ cover Om':>11s} {'s8':>4s}")
    for label in ["CNN", "P(k) only", "P(k) + mean density"]:
        rmse, cover = results[label][K_NYQ]
        print(f"  {label:22s} | {rmse[0]:8.4f} {rmse[1]:8.4f} | {100 * cover[0]:10.0f}% {100 * cover[1]:3.0f}%")

    ytr, yva = d.Y_train.numpy().astype(np.float64), d.Y_val.numpy().astype(np.float64)
    test_rmse = lambda mean_norm: np.sqrt(np.mean((d.denorm(mean_norm) - d.truth_test) ** 2, axis=0))

    # ---------------------------------------------------------------------------------------------
    if RUN_BASELINE_CHECK and want(4):
        section("4. Baseline sanity check: is the P(k) MLP as good as P(k) can be?")
        # this comparison makes sure the MLP (multilayer perceptron, a small fully connected network) wasn't just
        # poorly trained. if it has the same or slightly less error than the linear and quadratic regressions, that
        # increases confidence that it is fitting the data, but hitting limitations because of lack of information
        # (P(k) alone doesn't have enough info)
        print(f"  {'k_max':>6s} | {'features':20s} | {'MLP (150 ep)':>14s} | {'MLP (500 ep)':>14s} | "
              f"{'linear ridge':>14s} | {'quadratic ridge':>15s}")
        for with_mean, flabel in [(False, "P(k) only"), (True, "P(k) + mean density")]:
            for kmax in CUTOFFS:
                Ftr, Fva, Fte = (F_of(i, kmax, with_mean) for i in (d.train_idx, d.val_idx, d.test_idx))
                mlp150 = results[flabel][kmax][0]
                # the 500-epoch MLP is run only with all scales, to keep this section fast
                mlp500 = (test_rmse(train_mlp(Ftr, d.Y_train, Fva, d.Y_val, epochs=500)(Fte)[0])
                          if kmax == K_NYQ else None)
                lin = test_rmse(ridge_predict(Ftr, ytr, Fva, yva, Fte))
                quad = test_rmse(ridge_predict(Ftr, ytr, Fva, yva, Fte, quadratic=True))
                m500 = f"{mlp500[0]:6.4f} {mlp500[1]:7.4f}" if mlp500 is not None else f"{'-':>6s} {'-':>7s}"
                print(f"  {kmax:6.1f} | {flabel:20s} | {mlp150[0]:6.4f} {mlp150[1]:7.4f} | {m500} | "
                      f"{lin[0]:6.4f} {lin[1]:7.4f} | {quad[0]:6.4f} {quad[1]:8.4f}", flush=True)

    # ---------------------------------------------------------------------------------------------
    if RUN_LOG_CUTOFF and want(5):
        section("5. Scale-cutoff test, log-density filter (one CNN per cutoff)")
        plot_scales(d.X_test[:1])
        for kmax in LOG_CUTS:
            print(f"CNN with log-density k_max = {kmax:g} h/Mpc")
            net, _ = train_cnn(lowpass(d.X_train, kmax), d.Y_train, lowpass(d.X_val, kmax), d.Y_val,
                               HERE / f"cosmo_cnn_kmax{kmax:g}.pt", device)
            rmse, _ = record(results, test_preds, "CNN", kmax, d, *predict_net(net, lowpass(d.X_test, kmax), device))
            print(f"  test RMSE  Om {rmse[0]:.4f}  s8 {rmse[1]:.4f}")

    # ---------------------------------------------------------------------------------------------
    if RUN_LINEAR_CUTOFF and want(6):
        section("6. Scale-cutoff test, linear-density filter (one CNN per cutoff)")
        # with no cutoff it's the same network as the full-resolution CNN
        results["CNN (linear filter)"] = {K_NYQ: results["CNN"][K_NYQ]}
        test_preds["CNN (linear filter)"] = {K_NYQ: test_preds["CNN"][K_NYQ]}
        t_tr, t_va, t_te = (torch.from_numpy(i) for i in (d.train_idx, d.val_idx, d.test_idx))
        for kmax in LIN_CUTS:
            print(f"CNN with linear-density Gaussian filter, k_max = {kmax:g} h/Mpc (R = {2 / kmax:.2f} Mpc/h)")
            raw, frac = linear_filter_log(d.maps, np.arange(len(d.maps)), kmax, pk["kmag"], d.norm_mean)
            Xall = standardize(raw, *linear_stats(d, kmax, pk["kmag"]))
            del raw
            print(f"  {100 * frac:.4f}% of pixels clipped (should be ~0)")
            if kmax == LIN_CUTS[0]:
                plot_filter_comparison(
                    [(d.X_test[:1], "unfiltered"),
                     (lowpass(d.X_test[:1], kmax), f"log-density filter, k_max={kmax:g}"),
                     (Xall[t_te[:1]], f"linear-density filter, k_max={kmax:g}")], "filter_comparison.png")
            net, _ = train_cnn(Xall[t_tr], d.Y_train, Xall[t_va], d.Y_val,
                               HERE / f"cosmo_cnn_gausskmax{kmax:g}.pt", device)
            rmse, _ = record(results, test_preds, "CNN (linear filter)", kmax, d,
                             *predict_net(net, Xall[t_te], device))
            msg = f"  test RMSE  Om {rmse[0]:.4f}  s8 {rmse[1]:.4f}"
            if kmax in results.get("CNN", {}):
                r_log = results["CNN"][kmax][0]
                msg += f"   (log-filter CNN: Om {r_log[0]:.4f}  s8 {r_log[1]:.4f})"
            print(msg)
            del Xall

    # ---------------------------------------------------------------------------------------------
    if RUN_FISHER and want(7):
        section("7. Fisher forecast: the best error any method using these P(k) features could reach")
        d.log_pk_cv, d.log_rho_cv = pk_of_maps(d.maps_cv, pk["W"])
        for with_mean, flabel in [(False, "P(k) only"), (True, "P(k) + mean density")]:
            rep = fisher_report(d, pk, K_NYQ, with_mean)
            print(f"----- {flabel} (all scales) -----")
            print("Fisher forecast, single map at the fiducial cosmology:")
            for name, s in rep.items():
                print(f"  {name:38s} Om {s[0]:.4f}   s8 {s[1]:.4f}")
            Ftr, Fva, Fte = (F_of(i, K_NYQ, with_mean) for i in (d.train_idx, d.val_idx, d.test_idx))
            Fcv = feats(d.log_pk_cv, d.log_rho_cv, K_NYQ, with_mean, pk["k_hi"])
            mlp = train_mlp(Ftr, d.Y_train, Fva, d.Y_val)
            methods = {"linear ridge":    lambda Fx: ridge_predict(Ftr, ytr, Fva, yva, Fx),
                       "quadratic ridge": lambda Fx: ridge_predict(Ftr, ytr, Fva, yva, Fx, quadratic=True),
                       "MLP (150 ep)":    lambda Fx: mlp(Fx)[0]}
            print("Regressors:           LH test RMSE        |   CV scatter        |   CV bias")
            for mname, fn in methods.items():
                rmse_lh = test_rmse(fn(Fte))
                p_cv = d.denorm(fn(Fcv))
                scat, bias = p_cv.std(0), p_cv.mean(0) - d.fid
                print(f"  {mname:16s}  Om {rmse_lh[0]:.4f} s8 {rmse_lh[1]:.4f} | Om {scat[0]:.4f} s8 {scat[1]:.4f} "
                      f"| Om {bias[0]:+.4f} s8 {bias[1]:+.4f}")
        print("Compare: LH test RMSE <-> 'expected RMSE (with prior)';  "
              "CV scatter <-> 'optimal-estimator scatter at fiducial'")
        for flabel, with_mean in [("P(k) + mean density", True), ("P(k) only", False)]:
            results[f"Fisher: {flabel}"] = {k: (fisher_report(d, pk, k, with_mean)["expected RMSE (with prior)"], None)
                                            for k in CUTOFFS}

    # ---------------------------------------------------------------------------------------------
    errbars = {}
    if RUN_BOOTSTRAP and want(8):
        section("8. Bootstrap error bars")
        # Resample whole SIMULATIONS with replacement (a sim's 15 maps are not independent, so they stay
        # together). Every model uses the same resamples, so differences between models are "paired".
        # Not included: training randomness (a different seed would also shift each CNN's RMSE).
        boot_rng = np.random.default_rng(123)
        n_test_sims = len(d.test_idx) // 15
        boot_rows = (boot_rng.integers(0, n_test_sims, size=(N_BOOT, n_test_sims))[:, :, None] * 15
                     + np.arange(15)).reshape(N_BOOT, -1)
        boot = {}
        for key, per_k in test_preds.items():
            boot[key], errbars[key] = {}, {}
            for kmax, p in per_k.items():
                sq = (p - d.truth_test) ** 2
                boot[key][kmax] = np.sqrt(sq[boot_rows].mean(axis=1))     # (N_BOOT, 2)
                errbars[key][kmax] = boot[key][kmax].std(axis=0)
        print(f"  {'model':22s} {'k_max':>6s} |  RMSE Om ± boot    |  RMSE s8 ± boot")
        for key in test_preds:
            for kmax in sorted(test_preds[key]):
                r, e = results[key][kmax][0], errbars[key][kmax]
                print(f"  {key:22s} {kmax:6.1f} | {r[0]:.4f} ± {e[0]:.4f}   | {r[1]:.4f} ± {e[1]:.4f}")
        if "CNN (linear filter)" in boot:
            print("\n  linear-filter minus log-filter CNN RMSE (negative = linear filter better), ± paired bootstrap std")
            for kmax in LIN_CUTS:
                if kmax not in boot.get("CNN", {}):
                    continue
                diff = boot["CNN (linear filter)"][kmax] - boot["CNN"][kmax]
                point = results["CNN (linear filter)"][kmax][0] - results["CNN"][kmax][0]
                sd = diff.std(axis=0)
                print(f"    k_max {kmax:g}:  Om {point[0]:+.4f} ± {sd[0]:.4f} ({abs(point[0]) / sd[0]:.1f} sigma)   "
                      f"s8 {point[1]:+.4f} ± {sd[1]:.4f} ({abs(point[1]) / sd[1]:.1f} sigma)")

    if any(want(n) for n in (5, 6, 7, 8)):     # otherwise the plot would be redrawn with most curves missing
        section("Final scale-cutoff plot")
        plot_cutoffs(results, errbars, d.y_span, "scale_comparison.png")

    # ---------------------------------------------------------------------------------------------
    if RUN_HYDRO and want(9):
        section("9. Baryon test: N-body-trained models on hydrodynamic maps of the same test universes")
        if not (MAPS_HYDRO.exists() and PARAMS_HYDRO.exists()):
            print(f"  {MAPS_HYDRO.name} or {PARAMS_HYDRO.name} not found; skipping")
        else:
            hp, feedback = hydro_test(d, pk, test_preds, device)
            shifts = hydro_report(d, results, test_preds, hp)
            fb_sim = report_feedback(shifts, feedback)
            plot_hydro_pred_vs_true(d, test_preds["CNN"][K_NYQ], hp["CNN"][K_NYQ])
            plot_hydro_shift(shifts)
            plot_hydro_rmse(d, results, hp)
            plot_shift_vs_feedback(shifts, fb_sim)

    # ---------------------------------------------------------------------------------------------
    if RUN_TRAIN_HYDRO and want(10):
        section("10. Train on hydro maps: does training on realistic maps remove the baryon bias?")
        if not (MAPS_HYDRO.exists() and PARAMS_HYDRO.exists()):
            print(f"  {MAPS_HYDRO.name} or {PARAMS_HYDRO.name} not found; skipping")
        else:
            preds, feedback, mh = train_on_hydro(d, device)
            print("Hydro-trained CNN on hydro test maps:")
            evaluate_main_cnn(d, *preds[("hydro", "hydro")], fig_name="pred_vs_true_hydro_trained.png",
                              title_note="\n(CNN trained and tested on hydro maps)")
            report_train_test(d, preds)
            report_feedback_errors(d, preds, feedback)
            hydro_pk = pk_hydro_baseline(d, pk, mh, results)
            plot_train_test(d, preds, hydro_pk)

    # ---------------------------------------------------------------------------------------------
    if RUN_NPE and want(11):
        section("11. Neural posterior estimation: full posteriors for (Omega_m, sigma_8) from single maps")
        try:
            import sbi  # noqa: F401
        except ImportError:
            print("  the sbi package is not installed (pip install sbi); skipping")
        else:
            run_npe(d, device, test_preds["CNN"][K_NYQ])

    print(f"\nDone in {(time.time() - t_start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
