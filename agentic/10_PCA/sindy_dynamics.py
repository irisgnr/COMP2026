#!/usr/bin/env python3
"""
Symbolic regression of eigenworm dynamics (SINDy: sparse identification of
nonlinear dynamics), separately for each strain and crawling direction.

For the first --n-modes eigenworm amplitudes a = (a1, ..., a4) of the shared
reference (N2) basis, find sparse equations

    da_k/dt = c_k0 + sum_j  xi_kj * theta_j(a)

where theta_j runs over every monomial of a up to --degree (with 4 modes and
degree 3: 34 candidate terms such as a2, a1 a3, a2^2 a3, ...). Most xi_kj are
forced to zero by sequentially thresholded least squares (STLSQ), so each
equation keeps only the terms the data needs.

How sparse? Per equation, the threshold is chosen by leave-one-worm-out
cross-validation: the sparsest model whose held-out R^2 is within one standard
error (across left-out worms) of the best one (--select tol: within --tol).

Which coefficients are reliable? A worm bootstrap (--n-boot) refits each
equation on resamples of whole worms at the chosen threshold and reports, per
term, how often it is kept and a 95% interval for its coefficient. Thresholds act on standardised coefficients (target change in SDs
per SD of the term), so they are comparable across terms and strains.

Validation, besides held-out R^2:
  - the fitted model is integrated from the start of real bouts and its
    trajectory in the body-wave plane is overlaid on the data;
  - it is also run for 60 s to see its long-run behaviour: a sustained body
    wave (limit cycle, with its phase velocity), decay to a fixed point (no
    sustained wave), or divergence.

Frame labels (forward / backward / paused), gap bridging, the basis and the
forward sign are exactly those of compare_strains.py.

Usage:
  python sindy_dynamics.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data
  python sindy_dynamics.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data \\
      --degree 2 --smooth 0.15 --out sindy_results

Requires: numpy, matplotlib, worms_pca.py and compare_strains.py in this folder.
"""

import argparse
import csv
import os
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_strains import (DIRS, _centred_diff, _runs, _segments, add_common_args,
                             fill_short_gaps, prepare)


# ---------------------------------------------------------------- library

def make_terms(n_vars, degree):
    """All monomials of degree 1..degree as tuples of variable indices."""
    return [c for d in range(1, degree + 1)
            for c in combinations_with_replacement(range(n_vars), d)]


def term_label(combo):
    if not combo:
        return "1"
    cnt = Counter(combo)
    return " ".join(f"a{v + 1}" + (f"^{p}" if p > 1 else "")
                    for v, p in sorted(cnt.items()))


def library(X, terms):
    return np.column_stack([np.prod(X[:, list(c)], axis=1) for c in terms])


# ---------------------------------------------------------------- regression

def stlsq(Th, y, lam, ridge=1e-6, max_iter=30):
    """
    Sequentially thresholded least squares on standardised columns.
    Returns (intercept, coefficients in original units, standardised coefs).
    The intercept is never thresholded.
    """
    mu, sd = Th.mean(axis=0), Th.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Th - mu) / sd
    ym, ys = y.mean(), y.std()
    ys = ys if ys > 0 else 1.0
    yz = (y - ym) / ys
    G = Z.T @ Z / len(Z)
    b = Z.T @ yz / len(Z)

    p = Z.shape[1]
    big = np.ones(p, bool)
    coef = np.zeros(p)
    for _ in range(max_iter):
        coef = np.zeros(p)
        idx = np.flatnonzero(big)
        if len(idx):
            coef[idx] = np.linalg.solve(G[np.ix_(idx, idx)] + ridge * np.eye(len(idx)),
                                        b[idx])
        new_big = np.abs(coef) >= lam
        if np.array_equal(new_big, big):
            break
        big = new_big
    coef[~big] = 0.0
    w = coef * ys / sd
    return ym - (w * mu).sum(), w, coef


def r2(y, yhat):
    sst = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - yhat) ** 2).sum() / sst if sst > 0 else np.nan


def make_folds(groups, min_fold):
    """Leave-one-worm-out folds; fall back to 5 contiguous blocks if < 2 worms."""
    big = [g for g in groups if len(g[0]) >= min_fold]
    if len(big) >= 2:
        folds = []
        for k in range(len(big)):
            tr = [g for q, g in enumerate(big) if q != k]
            folds.append((np.vstack([g[0] for g in tr]), np.vstack([g[1] for g in tr]),
                          big[k][0], big[k][1]))
        return folds, "leave-one-worm-out"
    X = np.vstack([g[0] for g in groups])
    Y = np.vstack([g[1] for g in groups])
    edges = np.linspace(0, len(X), 6).astype(int)
    folds = []
    for k in range(5):
        te = np.zeros(len(X), bool)
        te[edges[k]:edges[k + 1]] = True
        folds.append((X[~te], Y[~te], X[te], Y[te]))
    return folds, "5 contiguous blocks"


# ---------------------------------------------------------------- data

def smooth_runs(t, y, half_win_s, max_gap):
    """Moving average over +/- half_win_s within gap-free runs (y: (n, d))."""
    out = np.full(y.shape, np.nan)
    if len(t) < 3:
        return out
    w = int(round(half_win_s / np.nanmedian(np.diff(t))))
    ok = np.isfinite(y).all(axis=1)
    for s, e in _runs(t, ok, max_gap):
        seg = y[s:e]
        if w == 0:
            out[s:e] = seg
            continue
        k = 2 * w + 1
        if e - s < k:
            continue
        c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), seg]), axis=0)
        out[s + w:e - w] = (c[k:] - c[:-k]) / k
    return out


def assemble(worms, direction, n_modes, args):
    """
    Per worm: (a, da/dt) on real frames labelled `direction`, plus the smoothed
    trajectories and bouts for simulation.
    """
    groups, bouts = [], []
    for wd in worms:
        t, a = wd["t"], wd["a"][:, :n_modes]
        a_f, _ = fill_short_gaps(t, a, args.max_gap)
        a_s = smooth_runs(t, a_f, args.smooth, args.max_gap)
        da = _centred_diff(t, a_s, args.deriv_win, args.max_gap)
        use = (np.isfinite(a).all(axis=1) & np.isfinite(a_s).all(axis=1)
               & np.isfinite(da).all(axis=1) & (wd["s"] == direction))
        groups.append((a_s[use], da[use]))
        vals, st, en = _segments(wd["s"])
        for v, s0, e0 in zip(vals, st, en):
            if v == direction:
                seg = a_s[s0:e0]
                ok = np.isfinite(seg).all(axis=1)
                if ok.all():
                    bouts.append((t[s0:e0] - t[s0], seg))
    return groups, bouts


# ---------------------------------------------------------------- simulation

def rhs(a, models, terms):
    th = library(a[None, :], terms)[0]
    return np.array([c0 + th @ w for c0, w in models])


def simulate(models, terms, a0, dt, n_steps, bound):
    traj = np.full((n_steps + 1, len(a0)), np.nan)
    traj[0] = a = np.array(a0, float)
    for k in range(n_steps):
        k1 = rhs(a, models, terms)
        k2 = rhs(a + 0.5 * dt * k1, models, terms)
        k3 = rhs(a + 0.5 * dt * k2, models, terms)
        k4 = rhs(a + dt * k3, models, terms)
        a = a + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.isfinite(a).all() or np.abs(a).max() > bound:
            break
        traj[k + 1] = a
    return traj


def wave_stats(traj, pair, fsign, dt):
    """Mean phase velocity (cycles/s, + = forward) and mean radius of a trajectory."""
    i, j = pair
    ok = np.isfinite(traj).all(axis=1)
    if ok.sum() < 3:
        return np.nan, np.nan
    tr = traj[ok]
    ph = np.unwrap(np.arctan2(tr[:, j], tr[:, i]))
    omega = fsign * (ph[-1] - ph[0]) / ((len(tr) - 1) * dt) / (2 * np.pi)
    return omega, np.hypot(tr[:, i], tr[:, j]).mean()


# ---------------------------------------------------------------- fitting

def add_sindy_args(ap):
    ap.add_argument("--degree", type=int, default=3,
                    help="highest polynomial degree in the term library (default 3)")
    ap.add_argument("--smooth", type=float, default=0.1,
                    help="half-width (s) of the moving average applied to a(t) "
                         "before differentiating (default 0.1)")
    ap.add_argument("--deriv-win", type=float, default=0.1,
                    help="half-width (s) of the centred difference for da/dt "
                         "(default 0.1)")
    ap.add_argument("--lambdas", default="0,0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3",
                    help="thresholds (on standardised coefficients) to try")
    ap.add_argument("--select", choices=["1se", "tol"], default="1se",
                    help="threshold rule: '1se' = sparsest model whose held-out R^2 "
                         "is within one standard error (across left-out worms) of "
                         "the best; 'tol' = within --tol of the best (default 1se)")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="with --select tol: pick the sparsest model with CV R^2 >= "
                         "best - tol (default 0.01)")
    ap.add_argument("--min-fold", type=int, default=300,
                    help="a worm needs this many frames to be its own CV fold "
                         "(default 300)")
    ap.add_argument("--min-samples", type=int, default=1000,
                    help="skip strain/direction combinations with fewer frames "
                         "(default 1000)")


def fit_one(worms_n, d, nm, terms, lambdas, args):
    """
    Fit SINDy for one strain (its list of worm dicts) and direction d (+1/-1).
    Returns a result dict, or None if there are fewer than --min-samples frames.
    """
    groups, bouts = assemble(worms_n, d, nm, args)
    X = np.vstack([g[0] for g in groups])
    Y = np.vstack([g[1] for g in groups])
    if len(X) < args.min_samples:
        return None
    folds, how = make_folds(groups, args.min_fold)
    Th_folds = [(library(Xtr, terms), Ytr, library(Xte, terms), Yte)
                for Xtr, Ytr, Xte, Yte in folds]

    cv = np.full((nm, len(lambdas)), np.nan)
    cv_se = np.full((nm, len(lambdas)), np.nan)   # SE of the mean over folds
    cv_lin = np.zeros(nm)
    lin = [q for q, c in enumerate(terms) if len(c) == 1]
    for k in range(nm):
        for li, lam in enumerate(lambdas):
            sc = []
            for Thtr, Ytr, Thte, Yte in Th_folds:
                c0, w, _ = stlsq(Thtr, Ytr[:, k], lam)
                sc.append(r2(Yte[:, k], c0 + Thte @ w))
            sc = np.array(sc, float)
            cv[k, li] = np.nanmean(sc)
            nf = np.isfinite(sc).sum()
            if nf > 1:
                cv_se[k, li] = np.nanstd(sc, ddof=1) / np.sqrt(nf)
        # linear baseline (degree-1 terms only, no thresholding)
        sc = []
        for Thtr, Ytr, Thte, Yte in Th_folds:
            c0, w, _ = stlsq(Thtr[:, lin], Ytr[:, k], 0.0)
            sc.append(r2(Yte[:, k], c0 + Thte[:, lin] @ w))
        cv_lin[k] = np.nanmean(sc)

    Th = library(X, terms)
    models, chosen, fit_r2 = [], [], []
    for k in range(nm):
        b = int(np.nanargmax(cv[k]))
        if args.select == "1se" and np.isfinite(cv_se[k, b]):
            cut = cv[k, b] - cv_se[k, b]
        else:
            cut = cv[k, b] - args.tol
        ok = [li for li in range(len(lambdas)) if cv[k, li] >= cut]
        li = max(ok, key=lambda q: lambdas[q])
        c0, w, _ = stlsq(Th, Y[:, k], lambdas[li])
        models.append((c0, w))
        chosen.append(li)
        fit_r2.append(r2(Y[:, k], c0 + Th @ w))
    return dict(models=models, chosen=chosen, cv=cv, cv_se=cv_se, cv_lin=cv_lin,
                fit_r2=fit_r2, n=len(X), how=how, bouts=bouts, X=X, groups=groups)


def bootstrap_worms(R, terms, lambdas, n_boot, seed=0):
    """
    Refit every equation on n_boot resamples of whole worms (drawn with
    replacement), each at the threshold chosen for that equation on the full
    data. Returns W (n_boot, n_eq, n_terms), the coefficients of every refit
    (0 = term dropped), or None with fewer than 3 worms.
    """
    groups = [g for g in R["groups"] if len(g[0])]
    if len(groups) < 3 or n_boot <= 0:
        return None
    Ths = [library(g[0], terms) for g in groups]
    nm = groups[0][1].shape[1]
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, nm, len(terms)))
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        Th = np.vstack([Ths[q] for q in pick])
        Y = np.vstack([groups[q][1] for q in pick])
        for k in range(nm):
            W[b, k] = stlsq(Th, Y[:, k], lambdas[R["chosen"][k]])[1]
    return W


def stability(W):
    """Inclusion probability and 95% percentile interval of each coefficient."""
    inc = (W != 0).mean(axis=0)
    lo, hi = np.percentile(W, [2.5, 97.5], axis=0)
    robust = (lo > 0) | (hi < 0)          # interval excludes zero
    return inc, lo, hi, robust


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    add_sindy_args(ap)
    ap.add_argument("--sim-examples", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=200,
                    help="worm bootstrap resamples for coefficient stability "
                         "(default 200; 0 = skip)")
    ap.add_argument("--out", default="sindy_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D = prepare(args)
    names, worms, pair, fsign = D["names"], D["worms"], D["pair"], D["fsign"]
    nm = args.n_modes
    if max(pair) >= nm:
        print(f"note: wave pair {[p + 1 for p in pair]} is outside modes 1..{nm}; "
              "simulated phase velocities will be NaN")
    terms = make_terms(nm, args.degree)
    labels = [term_label(c) for c in terms]
    lambdas = [float(v) for v in args.lambdas.split(",")]
    print(f"\nSINDy on modes a1..a{nm}: {len(terms)} candidate terms "
          f"(polynomials up to degree {args.degree}) + constant")

    results = {}   # (strain, direction) -> dict
    for n in names:
        for d in (1, -1):
            R = fit_one(worms[n], d, nm, terms, lambdas, args)
            if R is None:
                print(f"\n[{n} / {DIRS[d]}] fewer than {args.min_samples} frames: skipped")
                continue
            results[(n, DIRS[d])] = R

    if not results:
        raise SystemExit("Nothing to fit.")

    if args.n_boot > 0:
        print(f"\nWorm bootstrap: {args.n_boot} resamples per strain/direction ...")
    for key, R in results.items():
        R["boot"] = bootstrap_worms(R, terms, lambdas, args.n_boot)
        R["stab"] = stability(R["boot"]) if R["boot"] is not None else None

    # ---- equations
    lines = []
    for (n, dname), R in results.items():
        lines.append(f"\n[{n} / {dname}]  n={R['n']} frames, CV: {R['how']}")
        for k in range(nm):
            c0, w = R["models"][k]
            parts = [f"{c0:+.3f}"] + [f"{w[q]:+.3f} {labels[q]}"
                                      for q in np.flatnonzero(w)]
            lam = lambdas[R["chosen"][k]]
            lines.append(f"  da{k+1}/dt = " + " ".join(parts))
            li = R["chosen"][k]
            lines.append(f"      {np.count_nonzero(w)} terms, threshold {lam}, "
                         f"R^2 fit {R['fit_r2'][k]:.3f}, "
                         f"CV {R['cv'][k, li]:.3f} +/- {R['cv_se'][k, li]:.3f} "
                         f"(linear model CV {R['cv_lin'][k]:.3f})")
            if R["stab"] is not None:
                inc, lo, hi, rob = (s[k] for s in R["stab"])
                keep = [q for q in np.flatnonzero(w) if rob[q]]
                lines.append("      robust (95% bootstrap interval excludes 0): " +
                             (", ".join(f"{labels[q]} [{lo[q]:+.2f}, {hi[q]:+.2f}]"
                                        for q in keep) if keep else "none"))
    text = "\n".join(lines)
    rule = ("sparsest within 1 SE of the best held-out R^2" if args.select == "1se"
            else f"sparsest within {args.tol} of the best held-out R^2")
    text = (f"\nThreshold rule: {rule}. CV = mean held-out R^2 +/- SE across folds." +
            (f"\nBootstrap: {args.n_boot} resamples of whole worms, refit at the "
             "chosen threshold." if args.n_boot > 0 else "") + text)
    print("\nDiscovered equations (units: amplitude per second)" + text)

    # ---- long-run behaviour and bout replays
    dt_sim = 1 / 30
    sim_text = ["\nLong-run behaviour of each model (60 s from the data's median "
                "radius, phase 0):"]
    summary_rows = []
    for (n, dname), R in results.items():
        X = R["X"]
        bound = 5 * np.abs(X).max()
        r_data = np.median(np.hypot(X[:, pair[0]], X[:, pair[1]])) \
            if max(pair) < nm else np.nan
        a0 = np.median(X, axis=0)
        if max(pair) < nm:
            a0[pair[0]], a0[pair[1]] = r_data, 0.0
        traj = simulate(R["models"], terms, a0, dt_sim, int(60 / dt_sim), bound)
        R["long"] = traj
        n_ok = np.isfinite(traj).all(axis=1).sum()
        late = traj[len(traj) // 2:]
        om, rad = wave_stats(late, pair, fsign, dt_sim)
        if n_ok < len(traj):
            verdict = f"diverges after {n_ok * dt_sim:.1f} s"
        elif not np.isfinite(rad):
            verdict = "n/a"
        elif rad < 0.2 * r_data:
            verdict = f"wave dies out (radius {rad:.2f} vs data {r_data:.2f})"
        else:
            verdict = (f"sustained wave: {om:+.3f} cycles/s, radius {rad:.2f} "
                       f"(data {r_data:.2f})")
        sim_text.append(f"  {n:>8} / {dname:<8}: {verdict}")
        summary_rows.append(dict(strain=n, direction=dname, frames=R["n"],
                                 long_run=verdict, sim_phase_velocity_cps=om,
                                 sim_radius=rad, data_radius=r_data))
    print("\n".join(sim_text))
    with open(os.path.join(args.out, "equations.txt"), "w") as fh:
        fh.write("Discovered equations (units: amplitude per second)" + text + "\n")
        fh.write("\n".join(sim_text) + "\n")

    # ---- coefficients table
    with open(os.path.join(args.out, "coefficients.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        cols = list(results)
        wr.writerow(["equation", "term"] + [f"{n}/{d}" for n, d in cols])
        for k in range(nm):
            wr.writerow([f"da{k+1}/dt", "1"] + [results[c]["models"][k][0] for c in cols])
            for q, lab in enumerate(labels):
                vals = [results[c]["models"][k][1][q] for c in cols]
                if any(v != 0 for v in vals):
                    wr.writerow([f"da{k+1}/dt", lab] + vals)

    # ---- bootstrap stability: table and figure
    boot = {c: R for c, R in results.items() if R["stab"] is not None}
    p_stab = p_stab_csv = None
    if boot:
        p_stab_csv = os.path.join(args.out, "sindy_bootstrap.csv")
        with open(p_stab_csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["strain", "direction", "equation", "term", "coef_full_fit",
                         "inclusion_prob", "ci95_lo", "ci95_hi", "robust"])
            for (n, dname), R in boot.items():
                inc, lo, hi, rob = R["stab"]
                for k in range(nm):
                    w = R["models"][k][1]
                    for q, lab in enumerate(labels):
                        if w[q] != 0 or inc[k, q] > 0:
                            wr.writerow([n, dname, f"da{k+1}/dt", lab, w[q],
                                         inc[k, q], lo[k, q], hi[k, q], bool(rob[k, q])])

        cols_b = list(boot)
        fig, ax = plt.subplots(1, nm, figsize=(3.2 * nm + 1.5, 9), squeeze=False)
        im = None
        for k in range(nm):
            active = [q for q in range(len(terms))
                      if any(boot[c]["models"][k][1][q] != 0
                             or boot[c]["stab"][0][k, q] >= 0.2 for c in cols_b)]
            a_ = ax[0, k]
            if active:
                M = np.array([[boot[c]["stab"][0][k, q] for c in cols_b] for q in active])
                im = a_.imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
                for r_, q in enumerate(active):
                    for c_, c in enumerate(cols_b):
                        v = boot[c]["models"][k][1][q]
                        star = "*" if boot[c]["stab"][3][k, q] else ""
                        if v != 0 or star:
                            a_.text(c_, r_, f"{v:.2f}{star}", ha="center", va="center",
                                    fontsize=7,
                                    color="w" if M[r_, c_] > 0.6 else "k")
            short = {"forward": "fwd", "backward": "bwd"}
            a_.set(xticks=range(len(cols_b)), yticks=range(len(active)),
                   yticklabels=[labels[q] for q in active])
            a_.set_xticklabels([f"{n}\n{short.get(d, d)}" for n, d in cols_b], fontsize=8)
            a_.set_title(f"da{k+1}/dt", fontsize=10)
        if im is not None:
            fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.5,
                         label="inclusion probability (worm bootstrap)")
        fig.suptitle(f"Coefficient stability over {args.n_boot} worm resamples  "
                     "(colour: how often the term is kept; number: full-data "
                     "coefficient; * = 95% interval excludes 0)", fontsize=10)
        p_stab = os.path.join(args.out, "sindy_stability.png")
        fig.savefig(p_stab, dpi=130)
        plt.close(fig)

    # ---- figure: coefficients per equation
    cols = list(results)
    fig, ax = plt.subplots(1, nm, figsize=(3.2 * nm + 1, 9), squeeze=False)
    for k in range(nm):
        active = [q for q in range(len(terms))
                  if any(results[c]["models"][k][1][q] != 0 for c in cols)]
        M = np.array([[results[c]["models"][k][1][q] for c in cols] for q in active])
        a_ = ax[0, k]
        if len(active):
            vmax = np.abs(M).max()
            a_.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            for (r_, q), v in np.ndenumerate(M):
                if v != 0:
                    a_.text(q, r_, f"{v:.2f}", ha="center", va="center", fontsize=7)
        a_.set(xticks=range(len(cols)), yticks=range(len(active)),
               yticklabels=[labels[q] for q in active])
        short = {"forward": "fwd", "backward": "bwd"}
        a_.set_xticklabels([f"{n}\n{short.get(d, d)}" for n, d in cols], fontsize=8)
        a_.set_title(f"da{k+1}/dt", fontsize=10)
    fig.suptitle("SINDy coefficients (blank = term not selected)", fontsize=11)
    fig.tight_layout()
    p1 = os.path.join(args.out, "sindy_coefficients.png")
    fig.savefig(p1, dpi=130)

    # ---- figure: CV curves
    fig, ax = plt.subplots(1, nm, figsize=(4 * nm, 3.6), squeeze=False)
    for k in range(nm):
        for c, (key, R) in enumerate(results.items()):
            col = f"C{names.index(key[0])}"
            fwd = key[1] == "forward"
            ax[0, k].plot(lambdas, R["cv"][k], color=col,
                          linestyle="-" if fwd else (0, (4, 2)),
                          marker="." if fwd else "x", ms=5 if fwd else 4,
                          label=f"{key[0]} {key[1]}")
            ax[0, k].fill_between(lambdas, R["cv"][k] - R["cv_se"][k],
                                  R["cv"][k] + R["cv_se"][k], color=col,
                                  alpha=0.10 if fwd else 0.06, lw=0)
            li = R["chosen"][k]
            ax[0, k].plot(lambdas[li], R["cv"][k, li], "o", color=col, mfc="none", ms=9)
        ax[0, k].set(xlabel="threshold (standardised)", ylabel="held-out R²")
        ax[0, k].set_title(f"da{k+1}/dt\n(circle = chosen; band = ±1 SE across "
                           "left-out worms)", fontsize=9)
        ax[0, k].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7, handlelength=4.5)
    fig.tight_layout()
    p2 =os.path.join(args.out, "sindy_cv.png")
    fig.savefig(p2, dpi=130)

    # ---- figure: model vs data in the body-wave plane
    if max(pair) < nm:
        i, j = pair
        n_ex = args.sim_examples
        fig, ax = plt.subplots(len(results), n_ex + 1,
                               figsize=(3.4 * (n_ex + 1), 3.2 * len(results)),
                               squeeze=False)
        for row, ((n, dname), R) in enumerate(results.items()):
            bouts = sorted(R["bouts"], key=lambda b: -b[0][-1])[:n_ex]
            for c in range(n_ex):
                a_ = ax[row, c]
                if c >= len(bouts):
                    a_.axis("off")
                    continue
                tb, seg = bouts[c]
                T = min(tb[-1], 10.0)
                seg = seg[tb <= T]
                sim = simulate(R["models"], terms, seg[0], dt_sim, int(T / dt_sim),
                               5 * np.abs(R["X"]).max())
                a_.plot(seg[:, i], seg[:, j], color="0.6", lw=2, label="data")
                a_.plot(sim[:, i], sim[:, j], color=f"C{names.index(n)}", lw=1.2,
                        label="model")
                a_.plot(*seg[0, [i, j]], "ko", ms=4)
                a_.set(aspect="equal", title=f"{n} {dname}, bout {c+1} ({T:.1f} s)")
                a_.title.set_fontsize(9)
                if c == 0:
                    a_.legend(fontsize=7)
            a_ = ax[row, n_ex]
            L = R["long"]
            a_.plot(L[:, i], L[:, j], color=f"C{names.index(n)}", lw=0.8)
            a_.set(aspect="equal", title=f"{n} {dname}: 60 s free run")
            a_.title.set_fontsize(9)
            for a_ in ax[row]:
                a_.set_xlabel(f"a{i+1}", fontsize=8)
                a_.set_ylabel(f"a{j+1}", fontsize=8)
        fig.tight_layout()
        p3 = os.path.join(args.out, "sindy_simulations.png")
        fig.savefig(p3, dpi=130)
    else:
        p3 = "(skipped: wave pair not in the fitted modes)"

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
        wr.writeheader()
        wr.writerows(summary_rows)
    print(f"\nSaved {os.path.join(args.out, 'equations.txt')}\n      "
          f"{os.path.join(args.out, 'coefficients.csv')}\n      {p1}\n      {p2}\n"
          f"      {p3}\n      {os.path.join(args.out, 'summary.csv')}"
          + (f"\n      {p_stab}\n      {p_stab_csv}" if p_stab else ""))


if __name__ == "__main__":
    main()
