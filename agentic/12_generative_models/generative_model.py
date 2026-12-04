"""
Autoregressive generative model (PixelCNN) for the 2D Ising model.

    H = -J * sum_<ij> s_i s_j        J = k_B = 1, L x L lattice, periodic boundaries
    T_c = 2 / ln(1 + sqrt(2)) ~ 2.269

The model writes the probability of a whole configuration as a product of conditionals, taking the
spins in raster order (row by row, left to right):

    q(s) = prod_i q(s_i | s_1, ..., s_{i-1})

A PixelCNN with masked convolutions gives every conditional in one forward pass, so log q(s) is
exact and normalized. New configurations are generated one spin at a time.

Two ways to train it (--mode):
  mle   maximum likelihood on configurations from a Metropolis Monte Carlo sampler: minimize
        -log q(s) on the data, exactly like training a language model on text.
  var   variational, no data: minimize the free energy of the model,
            F_q = E_{s~q}[ E(s) + T log q(s) ]  >=  F_exact,
        with the REINFORCE (score-function) gradient. This is the "variational autoregressive
        network" of Wu, Wang & Zhang, PRL 122, 080602 (2019).
  both  train one model of each kind (default).

Each trained model is compared with Monte Carlo: energy per site, |magnetization| per site and
specific heat from its samples. For L <= 4 the 2^(L*L) states are enumerated as well, which gives
the exact free energy and the exact KL divergence between the Boltzmann distribution and the model.

Run:
    python generative_model.py                                  # L = 8, T = 2.0 2.269 3.0, both modes
    python generative_model.py --L 4 --T 2.269                  # small lattice, exact comparison
    python generative_model.py --L 16 --mode mle --T 1.8 2.269 2.8
    python generative_model.py --L 8 --mode var --var-steps 3000

Figures are saved to figures/ next to this script and trained models to models/.
Generating a sample costs L*L forward passes, so variational training (which samples at every step)
is much slower than maximum likelihood; it grows like L^4 on a CPU.
"""

import argparse
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tnf


HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
MODEL_DIR = HERE / "models"
TC = 2.0 / math.log(1.0 + math.sqrt(2.0))

# Colors for the three sources of samples (categorical slots 1-3), plus gray for exact references.
COLORS = {"MC": "#257de0", "MLE": "#f47230", "VAR": "#00b894", "exact": "#6b6b6b"}
MARKERS = {"MC": "o", "MLE": "s", "VAR": "^"}


# ==================================================================================================
# Ising model
# ==================================================================================================
def energy(s):
    """Total energy of each configuration. s: (B, 1, L, L) with spins +-1. Each bond counted once."""
    return -(s * torch.roll(s, 1, dims=2) + s * torch.roll(s, 1, dims=3)).sum(dim=(1, 2, 3))


def magnetization(s):
    return s.sum(dim=(1, 2, 3))


def observables(s, T):
    """Energy per site, |m| per site and specific heat per site from a batch of samples."""
    n_sites = s.shape[-1] * s.shape[-2]
    e = energy(s).double()
    m = magnetization(s).abs().double() / n_sites
    return {"E": (e.mean() / n_sites).item(),
            "absm": m.mean().item(),
            "C": (e.var() / T**2 / n_sites).item()}


def metropolis(L, T, n_samples, n_chains=200, n_therm=2000, thin=20, device="cpu"):
    """
    Configurations from the Boltzmann distribution by Metropolis Monte Carlo, n_chains in parallel.

    Checkerboard updates: sites of one color have all their neighbors on the other color, so half
    the lattice can be updated at once. Each sample also gets a random global flip s -> -s. That is
    an exact symmetry of H, and it fixes the fact that below T_c a Metropolis chain stays stuck with
    one sign of the magnetization. Near T_c the samples of one chain are still correlated
    (critical slowing down); a cluster algorithm (Wolff) would fix that.
    """
    beta = 1.0 / T
    s = (torch.randint(0, 2, (n_chains, 1, L, L), device=device) * 2 - 1).float()
    ii, jj = torch.meshgrid(torch.arange(L, device=device), torch.arange(L, device=device),
                            indexing="ij")
    colors = [((ii + jj) % 2 == c) for c in (0, 1)]

    def sweep(s):
        for mask in colors:
            nb = (torch.roll(s, 1, 2) + torch.roll(s, -1, 2) +
                  torch.roll(s, 1, 3) + torch.roll(s, -1, 3))
            d_e = 2.0 * s * nb                               # energy change if the spin flips
            flip = (torch.rand_like(s) < torch.exp(-beta * d_e)) & mask
            s = torch.where(flip, -s, s)
        return s

    for _ in range(n_therm):
        s = sweep(s)
    samples = []
    for _ in range(math.ceil(n_samples / n_chains)):
        for _ in range(thin):
            s = sweep(s)
        samples.append(s.clone())
    samples = torch.cat(samples)[:n_samples]
    sign = torch.randint(0, 2, (len(samples), 1, 1, 1), device=device) * 2 - 1
    return samples * sign


def all_states(L):
    """Every one of the 2^(L*L) configurations, shape (2^N, 1, L, L). Only sensible for L <= 4."""
    n = L * L
    idx = torch.arange(2**n)
    bits = (idx[:, None] >> torch.arange(n)) & 1
    return (bits * 2 - 1).float().view(-1, 1, L, L)


def exact_enumeration(L, T):
    """Exact Boltzmann distribution, free energy and observables by summing over all states."""
    s = all_states(L)
    n_sites = L * L
    e = energy(s).double()
    log_w = -e / T
    log_z = torch.logsumexp(log_w, 0)
    log_p = log_w - log_z
    p = log_p.exp()
    e_mean = (p * e).sum()
    return {"states": s, "log_p": log_p,
            "F": (-T * log_z / n_sites).item(),
            "E": (e_mean / n_sites).item(),
            "absm": (p * magnetization(s).abs().double()).sum().item() / n_sites,
            "C": (((p * e**2).sum() - e_mean**2) / T**2 / n_sites).item()}


def onsager(T):
    """Exact energy and spontaneous magnetization per site of the infinite 2D lattice."""
    beta = 1.0 / T
    k = 2.0 * math.sinh(2 * beta) / math.cosh(2 * beta)**2
    if abs(k - 1.0) < 1e-9:                                  # at T_c the elliptic term is 0 * inf
        u = -math.sqrt(2.0)
    else:
        a, b = 1.0, math.sqrt(max(1.0 - k * k, 0.0))         # K(k) = pi / (2 AGM(1, sqrt(1-k^2)))
        for _ in range(50):
            a, b = (a + b) / 2, math.sqrt(a * b)
        ellip_k = math.pi / (2 * a)
        u = -1.0 / math.tanh(2 * beta) * (
            1 + 2 / math.pi * (2 * math.tanh(2 * beta)**2 - 1) * ellip_k)
    m = (1 - math.sinh(2 * beta)**-4)**0.125 if T < TC else 0.0
    return u, m


# ==================================================================================================
# PixelCNN
# ==================================================================================================
class MaskedConv2d(nn.Conv2d):
    """
    Convolution that only looks at earlier sites in raster order.

    Type A also hides the center site (first layer: the output at site i must not see s_i).
    Type B keeps the center (later layers: the hidden features at site i already only depend on
    earlier spins, so they may be used).
    """

    def __init__(self, c_in, c_out, kernel, mask_type):
        super().__init__(c_in, c_out, kernel, padding=kernel // 2)
        mask = torch.ones_like(self.weight)
        c = kernel // 2
        mask[:, :, c, c + int(mask_type == "B"):] = 0        # center row: the center and right of it
        mask[:, :, c + 1:, :] = 0                            # every row below the center
        self.register_buffer("mask", mask)

    def forward(self, x):
        return tnf.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class PixelCNN(nn.Module):
    """
    q(s) for an L x L lattice of +-1 spins.

    The first layer has a (2L-1) x (2L-1) kernel, so every output site sees every earlier spin of the
    lattice. A stack of small masked kernels alone would have a "blind spot" up and to the right.
    Then residual blocks of type-B convolutions, and a 1x1 head giving the logit of
    q(s_i = +1 | earlier spins) at every site.

    z2=True makes the model exactly symmetric under s -> -s:  q_sym(s) = (q(s) + q(-s)) / 2.
    Sampling from it means sampling from q and flipping the whole lattice with probability 1/2.
    This keeps both magnetization sectors below T_c, which variational training otherwise tends to
    lose (it collapses onto one sector).
    """

    def __init__(self, L, width=16, depth=3, kernel=3, z2=True):
        super().__init__()
        self.L = L
        self.z2 = z2
        self.first = MaskedConv2d(1, width, 2 * L - 1, "A")
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.PReLU(width), MaskedConv2d(width, width, kernel, "B"))
            for _ in range(depth))
        self.head = nn.Sequential(nn.PReLU(width), MaskedConv2d(width, 1, 1, "B"))

    def logits(self, s):
        h = self.first(s)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)

    def _log_q(self, s):
        # log q(s_i | ...) = log sigmoid(s_i * logit_i) for s_i = +-1
        return tnf.logsigmoid(s * self.logits(s)).sum(dim=(1, 2, 3))

    def log_prob(self, s):
        log_q = self._log_q(s)
        if self.z2:
            log_q = torch.logaddexp(log_q, self._log_q(-s)) - math.log(2.0)
        return log_q

    @torch.no_grad()
    def sample(self, n):
        device = next(self.parameters()).device
        s = torch.zeros(n, 1, self.L, self.L, device=device)  # sites not yet drawn are masked out
        for i in range(self.L):
            for j in range(self.L):
                p_up = torch.sigmoid(self.logits(s)[:, :, i, j])
                s[:, :, i, j] = torch.bernoulli(p_up) * 2 - 1
        if self.z2:
            s = s * (torch.randint(0, 2, (n, 1, 1, 1), device=device) * 2 - 1)
        return s


@torch.no_grad()
def batched(fn, x, batch=4096):
    return torch.cat([fn(x[k:k + batch]) for k in range(0, len(x), batch)])


@torch.no_grad()
def sample_many(model, n, batch=1000):
    return torch.cat([model.sample(min(batch, n - k)) for k in range(0, n, batch)])


# ==================================================================================================
# Training
# ==================================================================================================
def train_mle(model, data, epochs, batch, lr, val_frac=0.1):
    """Maximum likelihood: minimize the negative log-likelihood per site (nats) of the MC data."""
    device = next(model.parameters()).device
    n_sites = model.L ** 2
    data = data[torch.randperm(len(data))]
    n_val = int(len(data) * val_frac)
    val, train = data[:n_val].to(device), data[n_val:].to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train": [], "val": []}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(train), device=device)
        total = 0.0
        for k in range(0, len(train), batch):
            x = train[perm[k:k + batch]]
            loss = -model.log_prob(x).mean() / n_sites
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        model.eval()
        val_nll = -batched(model.log_prob, val).mean().item() / n_sites
        hist["train"].append(total / len(train))
        hist["val"].append(val_nll)
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            print(f"    epoch {epoch + 1:4d}/{epochs}  NLL/site train {hist['train'][-1]:.4f}"
                  f"  val {val_nll:.4f}")
    return hist


def train_variational(model, T, steps, batch, lr):
    """
    Minimize beta*F_q = E_q[log q(s) + beta*E(s)] without any data.

    The samples come from the model itself, so the gradient is the score-function (REINFORCE) one:
        grad = E_q[ (f(s) - b) * grad log q(s) ],   f = log q + beta*E,   b = batch mean of f
    The baseline b only lowers the variance. beta is raised slowly from 0 to 1/T
    (beta_t = beta * (1 - anneal^t), reaching 99% of 1/T after 60% of the steps): starting hot
    avoids getting stuck in a bad mode early.
    """
    beta = 1.0 / T
    anneal = 0.01 ** (1.0 / (0.6 * steps))
    n_sites = model.L ** 2
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"beta": [], "F": []}
    for step in range(steps):
        beta_t = beta * (1 - anneal ** (step + 1))
        s = model.sample(batch)
        log_q = model.log_prob(s)
        with torch.no_grad():
            f = log_q + beta_t * energy(s)
            adv = f - f.mean()
        loss = (adv * log_q).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist["beta"].append(beta_t)
        hist["F"].append(f.mean().item() / beta_t / n_sites)   # F_q per site at the current beta_t
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"    step {step + 1:5d}/{steps}  beta {beta_t:.4f}  F_q/site {hist['F'][-1]:.5f}")
    return hist


# ==================================================================================================
# Evaluation
# ==================================================================================================
@torch.no_grad()
def evaluate(model, T, n_eval, exact=None):
    """Observables from model samples, the variational free energy, and the KL divergences if exact."""
    model.eval()
    n_sites = model.L ** 2
    s = sample_many(model, n_eval)
    res = observables(s, T)
    # F_q >= F_exact, with equality only if q is the Boltzmann distribution
    log_q = batched(model.log_prob, s).double()
    res["F_q"] = ((T * log_q + energy(s).double()).mean() / n_sites).item()
    res["samples"] = s[:8].cpu()
    if exact is not None:
        device = next(model.parameters()).device
        log_q_all = batched(model.log_prob, exact["states"].to(device)).double().cpu()
        p = exact["log_p"].exp()
        res["KL_pq"] = (p * (exact["log_p"] - log_q_all)).sum().item()           # KL(p || q)
        res["KL_qp"] = (log_q_all.exp() * (log_q_all - exact["log_p"])).sum().item()  # KL(q || p)
    return res


# ==================================================================================================
# Figures
# ==================================================================================================
def plot_training(histories, path):
    modes = [m for m in ("MLE", "VAR") if any(m in h for h in histories.values())]
    fig, axes = plt.subplots(1, len(modes), figsize=(5.5 * len(modes), 4), squeeze=False)
    temp_colors = plt.cm.Blues(np.linspace(0.45, 0.95, len(histories)))
    for ax, mode in zip(axes[0], modes):
        lims = []
        for (T, hist), c in zip(histories.items(), temp_colors):
            if mode not in hist:
                continue
            h = hist[mode]
            if mode == "MLE":
                x = np.arange(1, len(h["val"]) + 1)
                ax.plot(x, h["train"], color=c, lw=2, ls="--")
                ax.plot(x, h["val"], color=c, lw=2, label=f"T = {T:.3f}")
                ax.set(xlabel="epoch", ylabel="NLL per site (nats)",
                       title="Maximum likelihood (dashed: train, solid: validation)")
            else:
                ax.plot(np.arange(1, len(h["F"]) + 1), h["F"], color=c, lw=2, label=f"T = {T:.3f}")
                ax.set(xlabel="step", ylabel=r"$F_q$ per site at the current $\beta_t$",
                       title="Variational training")
                lims.append(np.percentile(h["F"][len(h["F"]) // 2:], [1, 99]))
        if lims:                                 # F_q at small beta_t is far below; zoom on the end
            lims = np.array(lims)
            ax.set_ylim(lims[:, 0].min() - 0.05, lims[:, 1].max() + 0.05)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_samples(results, path, n_show=4):
    temps = sorted(results)
    sources = [k for k in ("MC", "MLE", "VAR") if k in results[temps[0]]]
    fig, axes = plt.subplots(len(temps), len(sources) * n_show,
                             figsize=(1.3 * len(sources) * n_show, 1.5 * len(temps) + 0.4),
                             squeeze=False)
    for r, T in enumerate(temps):
        for c, src in enumerate(sources):
            for k in range(n_show):
                ax = axes[r, c * n_show + k]
                ax.imshow(results[T][src]["samples"][k, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0 and k == 0:
                    ax.set_title(src, loc="left", fontsize=11)
                if c == 0 and k == 0:
                    ax.set_ylabel(f"T = {T:.3f}")
    fig.suptitle("Monte Carlo samples vs samples generated by the PixelCNN (white: +1, black: -1)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_observables(results, L, path):
    temps = sorted(results)
    sources = [k for k in ("MC", "MLE", "VAR") if k in results[temps[0]]]
    t_fine = np.linspace(min(temps) * 0.9, max(temps) * 1.05, 300)
    exact_inf = np.array([onsager(t) for t in t_fine])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("E", "energy per site"), ("absm", "|m| per site"), ("C", "specific heat per site")]
    for ax, (key, label) in zip(axes, panels):
        if key in ("E", "absm"):
            ax.plot(t_fine, exact_inf[:, 0 if key == "E" else 1], color=COLORS["exact"], lw=1.5,
                    label=r"Onsager, $L=\infty$")
        for src in sources:
            ax.plot(temps, [results[T][src][key] for T in temps], color=COLORS[src], lw=2,
                    marker=MARKERS[src], ms=8, label=src)
        if "exact" in results[temps[0]]:
            ax.plot(temps, [results[T]["exact"][key] for T in temps], color=COLORS["exact"],
                    ls="none", marker="x", ms=9, mew=2, label=f"exact, L={L}")
        ax.axvline(TC, color=COLORS["exact"], lw=1, ls=":")
        ax.set(xlabel="T", title=label)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle(f"2D Ising model, L = {L}: Monte Carlo vs generative models (dotted line: T_c)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==================================================================================================
# Main
# ==================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=8, help="linear lattice size (even)")
    ap.add_argument("--T", type=float, nargs="+", default=[2.0, TC, 3.0], help="temperatures")
    ap.add_argument("--mode", choices=["mle", "var", "both"], default="both")
    ap.add_argument("--width", type=int, default=16, help="channels of the PixelCNN")
    ap.add_argument("--depth", type=int, default=3, help="residual blocks of the PixelCNN")
    ap.add_argument("--no-z2", action="store_true", help="do not symmetrize the model under s -> -s")
    ap.add_argument("--n-train", type=int, default=20000, help="MC configurations for MLE training")
    ap.add_argument("--epochs", type=int, default=30, help="MLE epochs")
    ap.add_argument("--var-steps", type=int, default=1500, help="variational training steps")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=5000, help="samples for the observables")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.L < 4 or args.L % 2:
        ap.error("--L must be even and at least 4 (the checkerboard update needs an even lattice)")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FIG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    L = args.L
    modes = ["MLE", "VAR"] if args.mode == "both" else [args.mode.upper()]
    print(f"L = {L}, T = {args.T}, modes = {modes}, device = {device}")

    results, histories = {}, {}
    for T in args.T:
        print(f"\n=== T = {T:.4f} ===")
        res, hist = {}, {}
        exact = exact_enumeration(L, T) if L <= 4 else None
        if exact is not None:
            res["exact"] = {k: exact[k] for k in ("F", "E", "absm", "C")}

        t0 = time.time()
        mc = metropolis(L, T, args.n_train + args.n_eval, device=device)
        res["MC"] = observables(mc[-args.n_eval:], T)
        res["MC"]["samples"] = mc[-8:].cpu()
        print(f"  Metropolis: {len(mc)} configurations in {time.time() - t0:.1f} s")

        for mode in modes:
            print(f"  -- {mode} --")
            model = PixelCNN(L, args.width, args.depth, z2=not args.no_z2).to(device)
            t0 = time.time()
            if mode == "MLE":
                hist[mode] = train_mle(model, mc[:args.n_train], args.epochs, args.batch, args.lr)
            else:
                hist[mode] = train_variational(model, T, args.var_steps, args.batch, args.lr)
            print(f"    trained in {time.time() - t0:.1f} s")
            res[mode] = evaluate(model, T, args.n_eval, exact)
            torch.save(model.state_dict(), MODEL_DIR / f"pixelcnn_{mode.lower()}_L{L}_T{T:.3f}.pt")
        results[T], histories[T] = res, hist

    # ---- summary table ----
    u_inf = {T: onsager(T) for T in args.T}
    print(f"\n{'T':>7} {'source':>6} {'E/site':>9} {'|m|/site':>9} {'C/site':>8} {'F_q/site':>9}"
          f" {'KL(p||q)':>9} {'KL(q||p)':>9}")
    for T in args.T:
        for src in ("exact", "MC", "MLE", "VAR"):
            if src not in results[T]:
                continue
            r = results[T][src]
            f = r.get("F_q", r.get("F", float("nan")))
            print(f"{T:7.3f} {src:>6} {r['E']:9.4f} {r['absm']:9.4f} {r['C']:8.4f} {f:9.4f}"
                  f" {r.get('KL_pq', float('nan')):9.4f} {r.get('KL_qp', float('nan')):9.4f}")
        print(f"{T:7.3f} {'L=inf':>6} {u_inf[T][0]:9.4f} {u_inf[T][1]:9.4f}")
    print("F_q is an upper bound on the exact free energy; MC has no F_q (its samples have no "
          "likelihood).")

    plot_training(histories, FIG_DIR / f"training_L{L}.png")
    plot_samples(results, FIG_DIR / f"samples_L{L}.png")
    if len(args.T) > 1:
        plot_observables(results, L, FIG_DIR / f"observables_L{L}.png")
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
