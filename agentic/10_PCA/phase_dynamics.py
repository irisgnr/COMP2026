#!/usr/bin/env python3
"""
Phase dynamics of the body wave, following Stephens et al. (2008) PLoS Comput
Biol 4: e1000028 ("Dimensionality and dynamics in the behavior of C. elegans").

The wave pair of eigenworm amplitudes (here a2, a3 of the shared N2 basis; in
the paper they were the first two modes) traces a ring, so the motion is
described by its phase phi(t). As a second-order stochastic (Langevin) system:

    dphi/dt   = omega                       (omega in cycles/s, + = forward)
    domega/dt = F(phi, omega) + sigma(phi, omega) * eta(t)

F and sigma are estimated directly from the data: bin every frame by
(phi, omega) and take the mean and standard deviation of the measured
acceleration domega/dt in each bin. Then, as in Figure 5 of the paper:

  A  F(phi, omega), the mean phase acceleration
  B  autocorrelation of the noise eta = (domega/dt - F) / sigma, compared with
     the autocorrelation of omega itself (noise should decorrelate faster)
  C  trajectories of the deterministic part (sigma = 0): early times in black,
     late times in red, i.e. the attractors (forward crawling, backward
     crawling, pauses)
  D  joint density of (phi, omega)
plus two panels about the estimate itself:
  E  sigma(phi, omega)
  F  reliability: |F| / jackknife standard error over worms (leave one worm
     out); bins below ~2 are not distinguishable from zero with this data

Per worm, the memory of omega is also measured (omega_memory.png), and again
inside crawling bouts only (crawl_memory.png), so that pausing does not
shorten it: bout = |omega| >= --crawl-omega for >= --crawl-min-bout s.

Frames are used only where the wave radius is above the --min-radius-exit
threshold of compare_strains.py (the phase is undefined near the origin).
Bins with fewer than --min-count frames are left blank.

Usage:
  python phase_dynamics.py --strain N2=WT_worm_data
  python phase_dynamics.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data \\
      --strain unc-7=unc-7_worm_data

Requires: numpy, matplotlib, worms_pca.py, compare_strains.py, sindy_dynamics.py.
"""

import argparse
import csv
import os
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from compare_strains import _centred_diff, _runs, add_common_args, fill_short_gaps, prepare
from sindy_dynamics import smooth_runs

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------- per worm

def worm_phase(wd, pair, fsign, args):
    """Smoothed phase (wrapped, + = forward), omega (cycles/s), domega/dt, radius."""
    t = wd["t"]
    a_f, _ = fill_short_gaps(t, wd["a"][:, list(pair)], args.max_gap)
    a_s = smooth_runs(t, a_f, args.smooth, args.max_gap)
    r = np.hypot(a_s[:, 0], a_s[:, 1])
    ph = fsign * np.arctan2(a_s[:, 1], a_s[:, 0])
    phu = np.full(len(t), np.nan)
    if len(t) >= 3:
        for s, e in _runs(t, np.isfinite(ph), args.max_gap):
            phu[s:e] = np.unwrap(ph[s:e])
    om = _centred_diff(t, phu, args.deriv_win, args.max_gap) / TWO_PI
    al = _centred_diff(t, om, args.deriv_win, args.max_gap)
    return dict(t=t, phi=np.angle(np.exp(1j * phu)), om=om, al=al, r=r)


# ---------------------------------------------------------------- binning

def bin_index(p, w, pe, we):
    n_p, n_w = len(pe) - 1, len(we) - 1
    ip = np.clip(np.digitize(p, pe) - 1, 0, n_p - 1)
    iw = np.digitize(w, we) - 1
    ok = np.isfinite(p) & np.isfinite(w) & (iw >= 0) & (iw < n_w)
    return ip, iw, ok


def bin_sums(p, w, a, pe, we):
    """Per-bin count, sum and sum of squares of a. Arrays are (omega, phi)."""
    ip, iw, ok = bin_index(p, w, pe, we)
    ok &= np.isfinite(a)
    shape = (len(we) - 1, len(pe) - 1)
    n, s1, s2 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(n, (iw[ok], ip[ok]), 1)
    np.add.at(s1, (iw[ok], ip[ok]), a[ok])
    np.add.at(s2, (iw[ok], ip[ok]), a[ok] ** 2)
    return np.stack([n, s1, s2])


def bin_stats(S, min_count):
    n, s1, s2 = S
    with np.errstate(invalid="ignore", divide="ignore"):
        F = s1 / n
        var = (s2 - n * F ** 2) / (n - 1)
    sig = np.sqrt(np.clip(var, 0, None))
    bad = n < max(min_count, 2)
    F[bad] = np.nan
    sig[bad] = np.nan
    return F, sig


def jackknife_se(S_worms, S_tot, min_count):
    """Leave-one-worm-out standard error of F per bin."""
    Fk = []
    for S in S_worms:
        if S[0].sum() > 0:
            Fk.append(bin_stats(S_tot - S, min_count)[0])
    if len(Fk) < 2:
        return np.full(S_tot[0].shape, np.nan)
    Fk = np.array(Fk)
    m = np.isfinite(Fk).sum(axis=0)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)       # bins empty in all folds
        mean = np.nanmean(Fk, axis=0)
        se = np.sqrt((m - 1) / m * np.nansum((Fk - mean) ** 2, axis=0))
    se[m < 2] = np.nan
    return se


# ---------------------------------------------------------------- correlations

def acf_sums(t, x, max_lag_s):
    """Lag times and pair sums/counts of x(t) x(t + lag) (x already centred)."""
    dt = np.nanmedian(np.diff(t))
    K = min(int(round(max_lag_s / dt)), len(x) - 1)
    num, cnt = np.zeros(K + 1), np.zeros(K + 1)
    for k in range(K + 1):
        p = x[:len(x) - k] * x[k:]
        ok = np.isfinite(p)
        num[k], cnt[k] = p[ok].sum(), ok.sum()
    return np.arange(K + 1) * dt, num, cnt


def pooled_acf(parts, tau):
    """Combine per-worm acf_sums (different frame rates) on a common lag grid."""
    num = np.zeros(len(tau))
    cnt = np.zeros(len(tau))
    for lags, n_, c_ in parts:
        if len(lags) < 2:
            continue
        inside = tau <= lags[-1]
        num[inside] += np.interp(tau[inside], lags, n_)
        cnt[inside] += np.interp(tau[inside], lags, c_)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / cnt
    return c / c[0]


def worm_memory(P, max_lag, min_frames):
    """
    Per-worm memory of the phase velocity, from the autocorrelation of
    omega - (the worm's own mean omega):
      tau_1e  first lag (s) where it falls below 1/e (linear interpolation;
              NaN if it never does within max_lag)
      acf_5s  autocorrelation at 5 s (long-term persistence)
    Returns (tau_1e, acf_5s, lags, acf) or NaNs if the worm has < min_frames.
    """
    om = P["om"]
    if np.isfinite(om).sum() < min_frames:
        return np.nan, np.nan, None, None
    lags, num, cnt = acf_sums(P["t"], om - np.nanmean(om), max_lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / cnt
    c = c / c[0]
    acf5 = float(np.interp(5.0, lags, c)) if lags[-1] >= 5.0 else np.nan
    return tau_1e(lags, c), acf5, lags, c


def tau_1e(lags, c):
    """First lag where c falls below 1/e (linear interpolation); NaN if never."""
    below = np.flatnonzero(c < 1 / np.e)
    if not len(below) or below[0] == 0:
        return np.nan
    k = below[0]
    return float(lags[k - 1] + (c[k - 1] - 1 / np.e) / (c[k - 1] - c[k])
                 * (lags[k] - lags[k - 1]))


def worm_crawling(P, args):
    """
    Phase-velocity memory restricted to crawling bouts, so that time spent
    paused does not shorten it.

    A bout is a gap-free run where omega, smoothed over +/- --crawl-smooth s,
    keeps one sign with |omega| >= --crawl-omega, lasting >= --crawl-min-bout s.
    Within bouts the raw omega minus the worm's mean omega for that direction
    is autocorrelated, counting only pairs of frames inside the same bout.

    Returns a dict:
      frac        share of the worm's valid frames spent in bouts
      back_share  share of bout time that is backward
      n_bouts, bout_med (median bout length, s)
      cv          median over bouts of std(omega) / |mean(omega)|
      tau         time for the within-bout autocorrelation to fall below 1/e
      part        (lags, num, cnt) for pooling; lags/acf for plotting
    """
    t, om = P["t"], P["om"]
    out = dict(frac=np.nan, back_share=np.nan, n_bouts=0, bout_med=np.nan,
               cv=np.nan, tau=np.nan, part=None, lags=None, acf=None)
    if np.isfinite(om).sum() < args.min_frames_worm:
        return out
    om_s = smooth_runs(t, om[:, None], args.crawl_smooth, args.max_gap)[:, 0]
    fin = np.isfinite(om) & np.isfinite(om_s)
    if not fin.any():
        return out
    bouts = []
    for sgn in (1, -1):
        mask = fin & (sgn * om_s >= args.crawl_omega)
        bouts += [(sgn, s, e) for s, e in _runs(t, mask, args.max_gap)
                  if t[e - 1] - t[s] >= args.crawl_min_bout]
    dur = np.array([t[e - 1] - t[s] for _, s, e in bouts])
    n_in = sum(e - s for _, s, e in bouts)
    out.update(frac=n_in / fin.sum(), n_bouts=len(bouts))
    if not bouts:
        return out
    out.update(bout_med=float(np.median(dur)),
               back_share=float(dur[np.array([b[0] < 0 for b in bouts])].sum()
                                / dur.sum()),
               cv=float(np.median([np.std(om[s:e]) / abs(np.mean(om[s:e]))
                                   for _, s, e in bouts])))
    if dur.sum() < args.min_crawl_time or len(bouts) < 3:
        return out

    dt = np.nanmedian(np.diff(t))
    K = int(round(args.crawl_max_lag / dt))
    num, cnt = np.zeros(K + 1), np.zeros(K + 1)
    for sgn in (1, -1):
        mine = [(s, e) for g, s, e in bouts if g == sgn]
        if not mine:
            continue
        m_dir = np.mean(np.concatenate([om[s:e] for s, e in mine]))
        for s, e in mine:
            _, n_, c_ = acf_sums(t[s:e], om[s:e] - m_dir, args.crawl_max_lag)
            n_, c_ = n_[:K + 1], c_[:K + 1]     # a bout's own dt may round to K + 1
            num[:len(n_)] += n_
            cnt[:len(c_)] += c_
    lags = np.arange(K + 1) * dt
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / cnt
    c = c / c[0]
    out.update(tau=tau_1e(lags, c), part=(lags, num, cnt), lags=lags, acf=c)
    return out


CRAWL_METRICS = [
    ("tau", "memory τ within bouts (s)", "speed memory while crawling"),
    ("cv", "std(ω) / |mean(ω)| per bout", "speed variability within bouts"),
    ("frac", "fraction of time in bouts", "time spent crawling"),
    ("bout_med", "median bout length (s)", "how long crawling bouts last"),
    ("back_share", "backward share of bout time", "share of crawling that is backward"),
]


def strip_panel(ax, names, values, ylabel, title, pvals):
    """One dot per worm, median bar, rank-test p-value above each strain."""
    rng = np.random.default_rng(1)
    for c_i, n in enumerate(names):
        v = np.asarray(values[n], float)
        v = v[np.isfinite(v)]
        ax.scatter(c_i + rng.uniform(-0.12, 0.12, len(v)), v, color=f"C{c_i}",
                   s=28, zorder=3)
        if len(v):
            ax.hlines(np.median(v), c_i - 0.25, c_i + 0.25, color="k", lw=2)
        pv = pvals.get(n, np.nan)
        if np.isfinite(pv):
            ax.text(c_i, 0.97, "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}",
                    ha="center", va="top", transform=ax.get_xaxis_transform(),
                    fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.grid(axis="y", alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))   # headroom for the p-values
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)


def rank_test(x, y, n_perm=20000, seed=0):
    """
    Two-sided permutation test on the difference in mean ranks (Mann-Whitney).
    Exact when the number of relabellings is small, otherwise Monte Carlo.
    """
    from itertools import combinations
    from math import comb
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    z = np.concatenate([x, y])
    ranks = np.argsort(np.argsort(z, kind="stable"), kind="stable") + 1.0
    for v in np.unique(z):                       # average ranks for ties
        ranks[z == v] = ranks[z == v].mean()
    n, nx = len(z), len(x)
    obs = abs(ranks[:nx].mean() - ranks[nx:].mean())
    tot = ranks.sum()

    def stat(idx):
        sx = ranks[list(idx)].sum()
        return abs(sx / nx - (tot - sx) / (n - nx))
    if comb(n, nx) <= 200000:
        stats = np.array([stat(c) for c in combinations(range(n), nx)])
    else:
        rng = np.random.default_rng(seed)
        stats = np.array([stat(rng.choice(n, nx, replace=False)) for _ in range(n_perm)])
    return float(np.mean(stats >= obs - 1e-12))


# ---------------------------------------------------------------- deterministic flow

def smooth_periodic(F, passes):
    """nan-aware 3x3 moving average, periodic in phi (axis 1); keeps NaN bins NaN."""
    for _ in range(passes):
        pad = np.pad(F, ((1, 1), (0, 0)), constant_values=np.nan)
        stack = [np.roll(pad, s, axis=1)[1 + dw:pad.shape[0] - 1 + dw]
                 for dw in (-1, 0, 1) for s in (-1, 0, 1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN neighbourhoods
            G = np.nanmean(stack, axis=0)
        F = np.where(np.isfinite(F), G, np.nan)
    return F


def make_interp(F, pc, wc):
    """Bilinear interpolation of F at (phi, omega); periodic in phi, NaN outside."""
    nw, n_p = F.shape
    dp, dw = pc[1] - pc[0], wc[1] - wc[0]

    def f(p, w):
        bad = ~(np.isfinite(p) & np.isfinite(w))
        p, w = np.where(bad, 0.0, p), np.where(bad, 0.0, w)
        x = ((p - pc[0]) / dp) % n_p
        y = (w - wc[0]) / dw
        i0 = np.floor(x).astype(int) % n_p
        i1 = (i0 + 1) % n_p
        fx = x - np.floor(x)
        inside = (y >= 0) & (y <= nw - 1) & ~bad
        yc = np.clip(y, 0, nw - 1 - 1e-9)
        j0 = np.floor(yc).astype(int)
        j1 = np.minimum(j0 + 1, nw - 1)
        fy = yc - j0
        v = (F[j0, i0] * (1 - fx) * (1 - fy) + F[j0, i1] * fx * (1 - fy)
             + F[j1, i0] * (1 - fx) * fy + F[j1, i1] * fx * fy)
        return np.where(inside, v, np.nan)
    return f


def deterministic_flow(F, pc, wc, p0, w0, T, dt):
    """RK4 of dphi/dt = 2 pi omega, domega/dt = F; stops where F is unknown."""
    f = make_interp(F, pc, wc)
    n = int(T / dt)
    out = np.full((n + 1, len(p0), 2), np.nan)
    P, W = np.array(p0, float), np.array(w0, float)
    alive = np.isfinite(f(P, W))
    out[0, :, 0], out[0, :, 1] = P, W
    for k in range(n):
        def rhs(p, w):
            return TWO_PI * w, f(p, w)
        k1 = rhs(P, W)
        k2 = rhs(P + 0.5 * dt * k1[0], W + 0.5 * dt * k1[1])
        k3 = rhs(P + 0.5 * dt * k2[0], W + 0.5 * dt * k2[1])
        k4 = rhs(P + dt * k3[0], W + dt * k3[1])
        P = P + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        W = W + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        alive &= np.isfinite(P) & np.isfinite(W)
        P, W = np.where(alive, P, np.nan), np.where(alive, W, np.nan)
        out[k + 1, :, 0], out[k + 1, :, 1] = P, W
        if not alive.any():
            break
    return out


def wrapped_line(p, w):
    """Wrap phase to (-pi, pi] and break the line at the wraps."""
    pw = np.angle(np.exp(1j * p))
    jump = np.abs(np.diff(pw)) > np.pi
    pw, w = pw.astype(float).copy(), w.astype(float).copy()
    idx = np.flatnonzero(jump) + 1
    return np.insert(pw, idx, np.nan), np.insert(w, idx, np.nan)


# ---------------------------------------------------------------- plotting

def panel_F(ax, R, ext, vmax):
    im = ax.imshow(R["F"], origin="lower", extent=ext, aspect="auto",
                   cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label="cycles/s²")
    ax.set_title("A  mean acceleration F(φ, ω)", fontsize=9)


def panel_density(ax, R, ext):
    n = R["S"][0]
    dens = n / n.sum() / (R["dp"] * R["dw"])
    pos = dens[dens > 0]
    im = ax.imshow(np.where(n > 0, dens, np.nan), origin="lower", extent=ext,
                   aspect="auto", cmap="jet",
                   norm=LogNorm(vmin=max(pos.min(), pos.max() * 1e-4), vmax=pos.max()))
    plt.colorbar(im, ax=ax, label="density")
    ax.set_title("D  joint density ρ(φ, ω)", fontsize=9)


def panel_flow(ax, R, ext, T, early):
    tr = R["flow"]
    dt = T / (len(tr) - 1)
    n_early = int(early / dt)
    n_late = int(0.7 * (len(tr) - 1))
    for q in range(tr.shape[1]):
        p, w = tr[:, q, 0], tr[:, q, 1]
        ok = np.isfinite(p)
        if ok.sum() < 2:
            continue
        x, y = wrapped_line(p[:n_early][ok[:n_early]], w[:n_early][ok[:n_early]])
        ax.plot(x, y, color="k", lw=0.5, alpha=0.6)
        if ok[n_late:].sum() > 1:
            x, y = wrapped_line(p[n_late:][ok[n_late:]], w[n_late:][ok[n_late:]])
            ax.plot(x, y, color="r", lw=1.5)
    ax.set(xlim=ext[:2], ylim=ext[2:])
    ax.set_title(f"C  deterministic trajectories\n(black: first {early:g} s, "
                 f"red: after {0.7 * T:.0f} s)", fontsize=9)


def label_axes(ax):
    ax.set_xlabel("φ (rad)", fontsize=8)
    ax.set_ylabel("ω (cycles/s, + = forward)", fontsize=8)
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_xticklabels(["−π", "0", "π"])


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--smooth", type=float, default=0.1,
                    help="half-width (s) of the moving average on a(t) (default 0.1)")
    ap.add_argument("--deriv-win", type=float, default=0.1,
                    help="half-width (s) of the centred differences for omega and "
                         "domega/dt (default 0.1)")
    ap.add_argument("--phi-bins", type=int, default=24)
    ap.add_argument("--omega-bins", type=int, default=30)
    ap.add_argument("--wmax", type=float,
                    help="omega axis range +/- (cycles/s; default: 99.5th percentile "
                         "of |omega| over all strains)")
    ap.add_argument("--min-count", type=int, default=30,
                    help="frames needed in a bin to estimate F there (default 30)")
    ap.add_argument("--max-lag", type=float, default=10.0,
                    help="longest lag (s) of the autocorrelations (default 10)")
    ap.add_argument("--flow-time", type=float, default=40.0,
                    help="seconds to integrate the deterministic flow (default 40)")
    ap.add_argument("--flow-early", type=float, default=4.0,
                    help="seconds of each trajectory drawn in black (default 4)")
    ap.add_argument("--flow-smooth", type=int, default=1,
                    help="3x3 smoothing passes on F before integrating (default 1)")
    ap.add_argument("--min-frames-worm", type=int, default=2000,
                    help="frames with a phase velocity a worm needs for its own "
                         "memory time (default 2000)")
    ap.add_argument("--crawl-omega", type=float, default=0.1,
                    help="|omega| (cycles/s) above which the worm counts as crawling "
                         "(default 0.1)")
    ap.add_argument("--crawl-smooth", type=float, default=0.5,
                    help="half-width (s) of the smoothing of omega used only to find "
                         "crawling bouts (default 0.5)")
    ap.add_argument("--crawl-min-bout", type=float, default=2.0,
                    help="shortest crawling bout (s) (default 2)")
    ap.add_argument("--crawl-max-lag", type=float, default=3.0,
                    help="longest lag (s) of the within-bout autocorrelation (default 3)")
    ap.add_argument("--min-crawl-time", type=float, default=20.0,
                    help="seconds of bouts a worm needs for its within-bout memory "
                         "time (default 20)")
    ap.add_argument("--out", default="phase_dynamics")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D = prepare(args)
    names, pair, fsign, r_min = D["names"], D["pair"], D["fsign"], D["r_off"]
    print(f"\nWave pair a{pair[0] + 1}, a{pair[1] + 1}; frames used where the radius "
          f">= {r_min:.2f}")

    # ---- phase, omega, acceleration per worm
    data = {}
    for n in names:
        ws = []
        for wd in D["worms"][n]:
            P = worm_phase(wd, pair, fsign, args)
            use = (np.isfinite(P["phi"]) & np.isfinite(P["om"]) & np.isfinite(P["al"])
                   & (P["r"] >= r_min))
            for key in ("phi", "om", "al"):
                P[key] = np.where(use, P[key], np.nan)
            ws.append(P)
        data[n] = ws

    all_om = np.concatenate([P["om"] for n in names for P in data[n]])
    wmax = args.wmax or float(np.nanpercentile(np.abs(all_om), 99.5))
    pe = np.linspace(-np.pi, np.pi, args.phi_bins + 1)
    we = np.linspace(-wmax, wmax, args.omega_bins + 1)
    pc, wc = 0.5 * (pe[1:] + pe[:-1]), 0.5 * (we[1:] + we[:-1])
    ext = [-np.pi, np.pi, -wmax, wmax]
    tau = np.arange(0, args.max_lag + 1e-9, 0.05)
    tau_c = np.arange(0, args.crawl_max_lag + 1e-9, 0.05)

    # ---- F, sigma, reliability, noise, flow per strain
    results, rows = {}, []
    for n in names:
        S_w = [bin_sums(P["phi"], P["om"], P["al"], pe, we) for P in data[n]]
        S = np.sum(S_w, axis=0)
        F, sig = bin_stats(S, args.min_count)
        se = jackknife_se(S_w, S, args.min_count)

        # noise eta = (domega/dt - F) / sigma, and omega, autocorrelations
        om_mean = np.nanmean(np.concatenate([P["om"] for P in data[n]]))
        eta_parts, om_parts = [], []
        for P in data[n]:
            ip, iw, ok = bin_index(P["phi"], P["om"], pe, we)
            eta = np.full(len(P["t"]), np.nan)
            Fi, si = F[iw[ok], ip[ok]], sig[iw[ok], ip[ok]]
            eta[ok] = (P["al"][ok] - Fi) / np.where(si > 0, si, np.nan)
            eta_parts.append(acf_sums(P["t"], eta, args.max_lag))
            om_parts.append(acf_sums(P["t"], P["om"] - om_mean, args.max_lag))
        acf_eta, acf_om = pooled_acf(eta_parts, tau), pooled_acf(om_parts, tau)
        mem = [(wd["label"],) + worm_memory(P, args.max_lag, args.min_frames_worm)
               for wd, P in zip(D["worms"][n], data[n])]
        crawl = [(wd["label"], worm_crawling(P, args))
                 for wd, P in zip(D["worms"][n], data[n])]

        # deterministic flow from a grid of starting points in the occupied region
        Fs = smooth_periodic(F, args.flow_smooth)
        occ = np.flatnonzero(np.isfinite(Fs).any(axis=1))
        p0, w0 = np.meshgrid(np.linspace(-np.pi, np.pi, 8, endpoint=False),
                             np.linspace(wc[occ[0]], wc[occ[-1]], 11))
        flow = deterministic_flow(Fs, pc, wc, p0.ravel(), w0.ravel(),
                                  args.flow_time, 0.02)

        occupied = np.isfinite(F)
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.abs(F) / se
        n_used = int(S[0].sum())
        row = dict(strain=n, worms=len(data[n]), frames_used=n_used,
                   bins_total=F.size, bins_estimated=int(occupied.sum()),
                   median_frames_per_bin=float(np.median(S[0][occupied]))
                   if occupied.any() else 0,
                   median_jackknife_se=float(np.nanmedian(se)),
                   frac_bins_F_above_2se=float(np.nanmean(snr[np.isfinite(snr)] > 2))
                   if np.isfinite(snr).any() else np.nan,
                   noise_corr_time_s=float(tau[np.argmax(acf_eta < 1 / np.e)])
                   if (acf_eta < 1 / np.e).any() else np.nan,
                   omega_corr_time_s=float(tau[np.argmax(acf_om < 1 / np.e)])
                   if (acf_om < 1 / np.e).any() else np.nan)
        rows.append(row)
        results[n] = dict(S=S, F=F, sig=sig, se=se, snr=snr, acf_eta=acf_eta,
                          acf_om=acf_om, flow=flow, dp=pe[1] - pe[0], dw=we[1] - we[0],
                          mem=mem, crawl=crawl,
                          acf_crawl=pooled_acf([cr["part"] for _, cr in crawl
                                                if cr["part"] is not None], tau_c)
                          if any(cr["part"] is not None for _, cr in crawl) else None)

    # ---- printout: is there enough data?
    print(f"\n{len(pc)} x {len(wc)} (phi x omega) bins, omega in +/- {wmax:.2f} cycles/s, "
          f">= {args.min_count} frames per estimated bin")
    print(f"{'':>10} {'worms':>6} {'frames':>8} {'bins':>9} {'med n/bin':>10} "
          f"{'|F|>2SE':>8} {'tau_eta':>8} {'tau_om':>7}")
    for r in rows:
        print(f"{r['strain']:>10} {r['worms']:>6} {r['frames_used']:>8} "
              f"{r['bins_estimated']:>4}/{r['bins_total']:<4} "
              f"{r['median_frames_per_bin']:>10.0f} "
              f"{100 * r['frac_bins_F_above_2se']:>7.0f}% "
              f"{r['noise_corr_time_s']:>7.2f}s {r['omega_corr_time_s']:>6.2f}s")
    print("  |F|>2SE: share of estimated bins where F differs from 0 by more than two "
          "leave-one-worm-out standard errors\n  tau: time for the autocorrelation "
          "to fall below 1/e (noise should be much shorter than omega)")

    # ---- per-worm memory of the phase velocity
    ref = D["ref"]
    print("\nPhase-velocity memory per worm (autocorrelation of omega minus the "
          "worm's mean):\n  tau = time to fall below 1/e;  acf(5 s) = correlation "
          "left after 5 s")
    tests = {}
    for n in names:
        taus = np.array([m[1] for m in results[n]["mem"]])
        a5s = np.array([m[2] for m in results[n]["mem"]])
        line = (f"{n:>10}: tau median {np.nanmedian(taus):.2f} s "
                f"[{np.nanmin(taus):.2f}-{np.nanmax(taus):.2f}], "
                f"acf(5 s) median {np.nanmedian(a5s):.2f} "
                f"[{np.nanmin(a5s):.2f}-{np.nanmax(a5s):.2f}], "
                f"{np.isfinite(taus).sum()} worms")
        if n != ref:
            ref_t = [m[1] for m in results[ref]["mem"]]
            ref_a = [m[2] for m in results[ref]["mem"]]
            tests[n] = (rank_test(taus, ref_t), rank_test(a5s, ref_a))
            line += f";  vs {ref}: p = {tests[n][0]:.4f} (tau), {tests[n][1]:.4f} (acf 5 s)"
        print(line)
    n_never = sum(np.isnan(m[1]) and m[3] is not None
                  for n in names for m in results[n]["mem"])
    if n_never:
        print(f"  ({n_never} worm(s) never fell below 1/e within {args.max_lag:g} s: "
              f"tau left blank; consider a larger --max-lag)")
    print("  p: two-sided permutation (rank) test, worms as the unit")

    with open(os.path.join(args.out, "per_worm_memory.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["strain", "worm", "tau_1e_s", "acf_5s"])
        for n in names:
            for lab, t1, a5, _, _ in results[n]["mem"]:
                wr.writerow([n, lab, t1, a5])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3),
                           gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    for c_i, n in enumerate(names):
        col = f"C{c_i}"
        for q, (_, _, _, lags, c) in enumerate(results[n]["mem"]):
            if lags is not None:
                ax[0].plot(lags, c, color=col, lw=0.7, alpha=0.5,
                           label=n if q == 0 else None)
        ax[0].plot(tau, results[n]["acf_om"], color=col, lw=2.2)
    for k, (key, ylabel, title) in enumerate([
            (1, "memory time τ (s)",
             f"time to fall below 1/e, per worm\n(bar: median; p: rank test vs {ref})"),
            (2, "autocorrelation at 5 s", "persistence after 5 s, per worm")]):
        strip_panel(ax[k + 1], names,
                    {n: [m[key] for m in results[n]["mem"]] for n in names},
                    ylabel, title, {n: tests[n][k] for n in tests})
    ax[0].axhline(1 / np.e, color="0.6", ls="--", lw=0.8)
    ax[0].axhline(0, color="0.8", lw=0.8)
    ax[0].set(xlabel="τ (s)", ylabel="⟨ω(t) ω(t+τ)⟩ (normalised)",
              title="phase-velocity autocorrelation\n(thin: each worm, thick: pooled; "
                    "dashed: 1/e)")
    ax[0].title.set_fontsize(9)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    p_mem = os.path.join(args.out, "omega_memory.png")
    fig.savefig(p_mem, dpi=130)
    plt.close(fig)

    # ---- memory within crawling bouts only (pauses excluded)
    print(f"\nWithin crawling bouts only (|omega| >= {args.crawl_omega:g} cycles/s after "
          f"+/- {args.crawl_smooth:g} s smoothing, bouts >= {args.crawl_min_bout:g} s):")
    crawl_tests = {key: {} for key, _, _ in CRAWL_METRICS}
    for n in names:
        print(f"  {n}:")
        for key, ylabel, _ in CRAWL_METRICS:
            v = np.array([cr[key] for _, cr in results[n]["crawl"]], float)
            line = f"    {ylabel:<30} "
            if np.isfinite(v).any():
                line += (f"median {np.nanmedian(v):6.2f} [{np.nanmin(v):.2f}-"
                         f"{np.nanmax(v):.2f}], {np.isfinite(v).sum()} worms")
            else:
                line += "no worms with enough crawling"
            if n != ref:
                vr = [cr[key] for _, cr in results[ref]["crawl"]]
                crawl_tests[key][n] = rank_test(v, vr)
                line += f";  vs {ref}: p = {crawl_tests[key][n]:.4f}"
            print(line)
    print("  CV: speed variability within a bout (std / |mean| of omega); bout time "
          "counts both directions")

    p_crawl_csv = os.path.join(args.out, "per_worm_crawling.csv")
    with open(p_crawl_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["strain", "worm", "n_bouts"] + [k for k, _, _ in CRAWL_METRICS])
        for n in names:
            for lab, cr in results[n]["crawl"]:
                wr.writerow([n, lab, cr["n_bouts"]] + [cr[k] for k, _, _ in CRAWL_METRICS])

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    ax = ax.ravel()
    for c_i, n in enumerate(names):
        col = f"C{c_i}"
        for q, (_, cr) in enumerate(results[n]["crawl"]):
            if cr["lags"] is not None:
                ax[0].plot(cr["lags"], cr["acf"], color=col, lw=0.7, alpha=0.5,
                           label=n if q == 0 else None)
        if results[n]["acf_crawl"] is not None:
            ax[0].plot(tau_c, results[n]["acf_crawl"], color=col, lw=2.2)
    ax[0].axhline(1 / np.e, color="0.6", ls="--", lw=0.8)
    ax[0].axhline(0, color="0.8", lw=0.8)
    ax[0].set(xlabel="τ (s)", ylabel="⟨δω(t) δω(t+τ)⟩ within bouts (normalised)")
    ax[0].set_title("phase-velocity autocorrelation, crawling bouts only\n"
                    "(thin: each worm, thick: pooled; dashed: 1/e)", fontsize=9)
    ax[0].legend(fontsize=8)
    for k, (key, ylabel, title) in enumerate(CRAWL_METRICS):
        strip_panel(ax[k + 1], names,
                    {n: [cr[key] for _, cr in results[n]["crawl"]] for n in names},
                    ylabel, title, crawl_tests[key])
    fig.suptitle(f"Crawling bouts: |ω| ≥ {args.crawl_omega:g} cycles/s for ≥ "
                 f"{args.crawl_min_bout:g} s  (one dot per worm; bar: median; p: rank test "
                 f"vs {ref})", fontsize=11)
    fig.tight_layout()
    p_crawl = os.path.join(args.out, "crawl_memory.png")
    fig.savefig(p_crawl, dpi=130)
    plt.close(fig)

    vmax = np.nanpercentile(np.abs(results[D["ref"]]["F"]), 98)

    # ---- per-strain detail figure (as Figure 5, plus sigma and reliability)
    paths = []
    for n in names:
        R = results[n]
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        panel_F(ax[0, 0], R, ext, vmax)
        a_ = ax[0, 1]
        a_.plot(tau, R["acf_eta"], color="r", label="⟨η(t) η(t+τ)⟩")
        a_.plot(tau, R["acf_om"], color="b", label="⟨ω(t) ω(t+τ)⟩")
        a_.axhline(0, color="0.7", lw=0.8)
        a_.set(xlabel="τ (s)", ylabel="autocorrelation")
        a_.set_title("B  noise vs phase-velocity correlations", fontsize=9)
        a_.legend(fontsize=8)
        panel_flow(ax[0, 2], R, ext, args.flow_time, args.flow_early)
        panel_density(ax[1, 0], R, ext)
        im = ax[1, 1].imshow(R["sig"], origin="lower", extent=ext, aspect="auto",
                             cmap="magma")
        plt.colorbar(im, ax=ax[1, 1], label="cycles/s²")
        ax[1, 1].set_title("E  noise amplitude σ(φ, ω)", fontsize=9)
        im = ax[1, 2].imshow(R["snr"], origin="lower", extent=ext, aspect="auto",
                             cmap="viridis", vmin=0, vmax=5)
        plt.colorbar(im, ax=ax[1, 2], label="|F| / SE")
        ax[1, 2].set_title("F  reliability: |F| / leave-one-worm-out SE\n"
                           "(> 2: F clearly non-zero)", fontsize=9)
        for a_ in (ax[0, 0], ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]):
            label_axes(a_)
        fig.suptitle(f"{n}: phase dynamics of the (a{pair[0] + 1}, a{pair[1] + 1}) body "
                     f"wave  ({rows[names.index(n)]['frames_used']} frames, "
                     f"{len(data[n])} worms)", fontsize=11)
        fig.tight_layout()
        p = os.path.join(args.out, f"phase_dynamics_{n}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)

    # ---- strains side by side: density, F, flow
    fig, ax = plt.subplots(len(names), 3, figsize=(14, 3.8 * len(names)), squeeze=False)
    for row_i, n in enumerate(names):
        R = results[n]
        panel_density(ax[row_i, 0], R, ext)
        panel_F(ax[row_i, 1], R, ext, vmax)
        panel_flow(ax[row_i, 2], R, ext, args.flow_time, args.flow_early)
        for a_ in ax[row_i]:
            label_axes(a_)
        ax[row_i, 0].set_ylabel(f"{n}\nω (cycles/s, + = forward)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(args.out, "phase_dynamics_strains.png")
    fig.savefig(p, dpi=130)
    paths.append(p)

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez(os.path.join(args.out, "phase_maps.npz"), phi_edges=pe, omega_edges=we,
             **{f"{k}_{n}": results[n][k] for n in names
                for k in ("F", "sig", "se")},
             **{f"counts_{n}": results[n]["S"][0] for n in names})
    print("\nSaved " + "\n      ".join(paths + [p_mem, p_crawl, p_crawl_csv,
                                                os.path.join(args.out, "per_worm_memory.csv"),
                                                os.path.join(args.out, "summary.csv"),
                                                os.path.join(args.out, "phase_maps.npz")]))


if __name__ == "__main__":
    main()
