#!/usr/bin/env python3
"""
Compare C. elegans strains (e.g. N2 vs unc-4) in one shared eigenworm basis.

  1. Eigenworms are computed from the reference strain only (default: the first
     --strain given). Every strain is projected onto that same basis, so the
     mode amplitudes a_k mean the same thing for all strains.
  2. For each strain:
       - variance captured by the reference basis (vs. the strain's own PCA),
       - the (a1, a2) distribution and the body-wave plane (default a2, a3),
       - body-wave phase velocity d(phase)/dt, split into forward / backward /
         paused, plus how long the forward and backward bouts last, and how
         bent the whole body is (a1) during forward vs backward crawling.
  3. A linear dynamical model  da/dt = A a + c  is fitted per strain and per
     crawling direction, and the fitted terms are compared.

Which way is forward: the eigenworm signs are arbitrary, so the sign of the
phase velocity has to be calibrated. By default this uses the raw skeleton
positions: the centroid velocity is projected onto the head direction
(centroid -> front of the body), which is > 0 when the worm moves toward its
head. The phase-velocity sign that agrees with that on the reference strain
is "forward", and the same sign is used for every strain (they share the
basis). The older rule (reference strain's median direction) is still
printed as a cross-check, or selected with --forward-from median.

Robustness:
  - Gaps: missing skeletons shorter than --max-gap seconds are bridged by
    linear interpolation (for the phase and centroid velocity only; posture
    statistics and the dynamics fit use real frames), and dropped frames
    shorter than --max-gap do not split a run.
  - Direction labels use hysteresis: a bout starts when |phase velocity|
    exceeds --thr and ends only when it falls below --thr-exit (or the wave
    radius falls below --min-radius-exit). Pauses shorter than --merge-gap
    between bouts of the same direction are merged, then bouts shorter than
    --min-bout are relabelled as paused.
  - Everything is also reported per worm (table, per_worm.csv, per_worm.png),
    so a strain difference can be checked against worm-to-worm variation.

Usage:
  python compare_strains.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data
  python compare_strains.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data \\
      --pair 2,3 --n-modes 4 --min-bout 0.5 --out strain_comparison

Requires: numpy, matplotlib, and worms_pca.py in the same folder.
"""

import argparse
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from worms_pca import collect_files, load_angles, pca

DIRS = {1: "forward", -1: "backward", 0: "paused"}
COLORS = {"forward": "tab:blue", "backward": "tab:red", "paused": "0.6",
          "no phase": "0.85"}


# ---------------------------------------------------------------- helpers

def valid_rows(tracks):
    angs = [row[2] for row in tracks]  # rows are (label, t, angles, ...)
    return np.vstack([a[np.isfinite(a).all(axis=1)] for a in angs])


def captured_variance(X, mean, evecs, kmax):
    """Cumulative fraction of X's variance (about `mean`) in the first k modes."""
    D = X - mean
    p = D @ evecs[:, :kmax]
    return np.cumsum((p ** 2).sum(axis=0)) / (D ** 2).sum()


def fill_short_gaps(t, y, max_gap):
    """
    Linearly interpolate runs of missing (NaN) frames whose bracketing valid
    frames are at most max_gap seconds apart. y: (n,) or (n, d).
    Returns (filled copy of y, bool mask of frames that were filled).
    """
    y = np.array(y, float, copy=True)
    y2 = y.reshape(len(y), -1)  # view into y
    ok = np.isfinite(y2).all(axis=1)
    idx = np.flatnonzero(ok)
    filled = np.zeros(len(y2), bool)
    if len(idx) >= 2:
        for g in np.flatnonzero(np.diff(idx) > 1):
            i0, i1 = idx[g], idx[g + 1]
            span = t[i1] - t[i0]
            if 0 < span <= max_gap:
                f = (t[i0 + 1:i1] - t[i0]) / span
                y2[i0 + 1:i1] = y2[i0] + f[:, None] * (y2[i1] - y2[i0])
                filled[i0 + 1:i1] = True
    return y, filled


def _runs(t, ok, max_gap):
    """(start, end) pairs of runs of ok frames with no time step > max_gap."""
    brk = np.ones(len(t), bool)                     # frame starts a new run
    brk[1:] = ~ok[:-1] | (np.diff(t) > max_gap)
    nxt = np.ones(len(t), bool)                     # next frame starts a new run
    nxt[:-1] = brk[1:] | ~ok[1:]
    return zip(np.flatnonzero(ok & brk), np.flatnonzero(ok & nxt) + 1)


def _centred_diff(t, y, half_win_s, max_gap):
    """Centred difference dy/dt over +/- half_win_s within gap-free runs."""
    out = np.full(y.shape, np.nan)
    if len(t) < 3:
        return out
    w = max(1, int(round(half_win_s / np.nanmedian(np.diff(t)))))
    ok = np.isfinite(y).all(axis=1) if y.ndim > 1 else np.isfinite(y)
    for s, e in _runs(t, ok, max_gap):
        if e - s <= 2 * w:
            continue
        dt = t[s + 2 * w:e] - t[s:e - 2 * w]
        dy = y[s + 2 * w:e] - y[s:e - 2 * w]
        out[s + w:e - w] = dy / (dt[:, None] if y.ndim > 1 else dt)
    return out


def phase_velocity(t, a, pair, half_win_s, max_gap):
    """
    Body-wave phase velocity in cycles/s from the quadrature pair (i, j):
    phase = atan2(a_j, a_i), unwrapped over gap-free runs, then differentiated
    with a centred difference over +/- half_win_s.
    Returns (omega, radius); omega is NaN near gaps and missing frames.
    """
    i, j = pair
    phi = np.arctan2(a[:, j], a[:, i])
    r = np.hypot(a[:, i], a[:, j])
    phu = np.full(len(t), np.nan)
    if len(t) >= 3:
        for s, e in _runs(t, np.isfinite(phi), max_gap):
            phu[s:e] = np.unwrap(phi[s:e])
    return _centred_diff(t, phu, half_win_s, max_gap) / (2 * np.pi), r


def body_velocity(t, kin, half_win_s, max_gap):
    """
    Independent direction measure from the raw skeleton: centroid velocity
    projected onto the head direction, in body lengths per second.
    > 0 = the body moves toward its head (forward), < 0 = toward its tail.
    """
    cen, head_dir, length = kin
    cen, _ = fill_short_gaps(t, cen, max_gap)
    hd, _ = fill_short_gaps(t, head_dir, max_gap)
    hd /= np.hypot(hd[:, 0], hd[:, 1])[:, None]
    v = _centred_diff(t, cen, half_win_s, max_gap)
    L = np.nanmedian(length) if np.isfinite(length).any() else np.nan
    return (v * hd).sum(axis=1) / L


def _segments(s):
    """Runs of equal state: (values, starts, ends); NaN is its own value (9)."""
    key = np.where(np.isnan(s), 9.0, s)
    change = np.flatnonzero(np.diff(key) != 0) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(s)]
    return key[starts], starts, ends


def _duration(t, s, e, dt):
    return t[e - 1] - t[s] + dt


def direction_state(omega_f, r, t, r_on, r_off, thr_on, thr_off,
                    merge_gap, min_bout):
    """
    +1 forward, -1 backward, 0 paused / not undulating, NaN = no phase.
    Hysteresis: enter a direction when the wave is big enough (r >= r_on) and
    |omega| > thr_on; stay in it until |omega| in that direction < thr_off or
    r < r_off. Then merge short same-direction interruptions and drop
    bouts shorter than min_bout.
    """
    n = len(omega_f)
    s = np.full(n, np.nan)
    cur = 0
    for k in range(n):
        w = omega_f[k]
        if not np.isfinite(w):
            cur = 0
            continue
        rk = r[k]
        if cur != 0 and (cur * w < thr_off or rk < r_off):
            cur = 0
        if cur == 0 and rk >= r_on:
            if w > thr_on:
                cur = 1
            elif w < -thr_on:
                cur = -1
        s[k] = cur
    if n < 2:
        return s
    dt = np.nanmedian(np.diff(t))

    # merge: a short pause between two bouts of the same direction
    vals, st, en = _segments(s)
    for q in range(1, len(vals) - 1):
        if (vals[q] == 0 and vals[q - 1] == vals[q + 1] and vals[q - 1] in (1, -1)
                and _duration(t, st[q], en[q], dt) <= merge_gap):
            s[st[q]:en[q]] = vals[q - 1]
    # drop: bouts that are too short to count as real forward/backward runs
    vals, st, en = _segments(s)
    for v, a, b in zip(vals, st, en):
        if v in (1, -1) and _duration(t, a, b, dt) < min_bout:
            s[a:b] = 0
    return s


def bout_durations(state, t, value):
    if len(t) < 2:
        return np.array([])
    dt = np.nanmedian(np.diff(t))
    vals, st, en = _segments(state)
    return np.array([_duration(t, a, b, dt) for v, a, b in zip(vals, st, en)
                     if v == value])


def direction_metrics(s, w, v, a1, speed_thr, min_frames=30):
    """Summary numbers for one worm or a pooled strain (NaN if too few frames)."""
    nan = float("nan")
    phased = np.isfinite(s)
    n_ph = int(phased.sum())
    m = dict(frames=len(s), phase_coverage=n_ph / max(len(s), 1))
    for d in (1, -1, 0):
        m[f"share_{DIRS[d]}"] = float(np.mean(s[phased] == d)) if n_ph else nan
        m[f"frac_all_{DIRS[d]}"] = float(np.mean(s == d)) if len(s) else nan
    m["frac_all_no phase"] = float(np.mean(~phased)) if len(s) else nan
    for d in (1, -1):
        name = DIRS[d]
        sel = s == d
        selv = sel & np.isfinite(v)
        m[f"n_{name}"] = int(sel.sum())
        # Of frames with a clear wave in this direction, how often does the
        # body actually move that way? Low for backward = backward waves that
        # fail to carry the body backward.
        m[f"follow_{name}"] = (float(np.mean(d * v[selv] > speed_thr))
                               if selv.sum() >= min_frames else nan)
        m[f"wave_speed_{name}"] = (float(np.median(np.abs(w[sel])))
                                   if sel.sum() >= min_frames else nan)
        sel_a = sel & np.isfinite(a1)
        m[f"a1_{name}"] = (float(np.median(a1[sel_a]))
                           if sel_a.sum() >= min_frames else nan)
        moving = d * v > speed_thr
        m[f"body_frac_{name}"] = float(np.mean(moving)) if len(v) else nan
        m[f"body_speed_{name}"] = (float(np.median(np.abs(v[moving])))
                                   if moving.sum() >= min_frames else nan)
    m["a1_shift_bwd_minus_fwd"] = m["a1_backward"] - m["a1_forward"]
    moving = np.isfinite(v) & (np.abs(v) > speed_thr)
    wave = (s == 1) | (s == -1)
    both = moving & wave
    m["wave_body_agreement"] = (float(np.mean(np.sign(v[both]) == s[both]))
                                if both.sum() >= min_frames else nan)
    return m


def fit_linear_dynamics(tracks, n_modes, which=None, min_samples=200):
    """
    Least-squares fit of the continuous-time linear model
        [a(t+dt) - a(t)] / dt = A a(t) + c       (A in 1/s)
    over modes 1..n_modes, using only consecutive real frame pairs that are
    both in state `which` (None = all frames). Dividing by each pair's own dt
    lets recordings with different frame rates (20-30 fps here) be pooled.
    """
    Xs, Ys = [], []
    for t, a, s in tracks:
        a = a[:, :n_modes]
        if len(t) < 2:
            continue
        dt = np.diff(t)
        good = np.isfinite(a).all(axis=1)
        use = good[:-1] & good[1:] & (dt < 1.5 * np.nanmedian(dt))
        if which is not None:
            use &= (s[:-1] == which) & (s[1:] == which)
        Xs.append(a[:-1][use])
        Ys.append(((a[1:] - a[:-1]) / dt[:, None])[use])
    X, Y = np.vstack(Xs), np.vstack(Ys)
    if len(X) < min_samples:
        return None
    Phi = np.hstack([X, np.ones((len(X), 1))])
    coef, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    A, c = coef[:-1].T, coef[-1]
    resid = Y - Phi @ coef
    r2 = 1 - (resid ** 2).sum() / ((Y - Y.mean(axis=0)) ** 2).sum()
    return dict(A=A, c=c, r2=r2, lam=np.linalg.eigvals(A), n=len(X))


def short_label(lab, n=34):
    lab = lab.replace(".wcon.zip", "").replace(".wcon", "")
    return lab if len(lab) <= n else "..." + lab[-(n - 3):]


def _pct(x):
    return "   n/a" if not np.isfinite(x) else f"{100 * x:5.1f}%"


def _num(x, fmt="6.3f"):
    return "   n/a" if not np.isfinite(x) else format(x, fmt)


# ---------------------------------------------------------------- shared setup

def add_common_args(ap):
    """Arguments for loading, the shared basis and direction labelling."""
    ap.add_argument("--strain", action="append", required=True,
                    metavar="NAME=FOLDER", help="strain name and its data folder/glob "
                    "(repeat for each strain)")
    ap.add_argument("--ref", help="strain whose eigenworms define the basis "
                    "(default: first --strain)")
    ap.add_argument("--n-points", type=int, default=49)
    ap.add_argument("--n-modes", type=int, default=4,
                    help="modes used in the dynamical model (default 4)")
    ap.add_argument("--pair", default="2,3",
                    help="1-based modes forming the body-wave quadrature pair "
                         "(default 2,3 - check the a2/a3 ring in eigenworms.png)")
    ap.add_argument("--half-win", type=float, default=0.25,
                    help="half-width (s) of the phase-derivative window (default 0.25)")
    ap.add_argument("--max-gap", type=float, default=0.3,
                    help="missing-skeleton gaps and dropped frames up to this many "
                         "seconds are bridged instead of splitting a run (default 0.3)")
    ap.add_argument("--thr", type=float, default=0.05,
                    help="|phase velocity| (cycles/s) needed to START a forward/"
                         "backward bout (default 0.05)")
    ap.add_argument("--thr-exit", type=float, default=0.02,
                    help="a bout ENDS when phase velocity in its direction drops "
                         "below this (default 0.02)")
    ap.add_argument("--min-radius", type=float, default=0.3,
                    help="wave radius (fraction of the reference strain's median) "
                         "needed to start a bout (default 0.3)")
    ap.add_argument("--min-radius-exit", type=float, default=0.2,
                    help="a bout ends when the wave radius drops below this "
                         "fraction (default 0.2)")
    ap.add_argument("--merge-gap", type=float, default=0.5,
                    help="pauses up to this long (s) between two bouts of the same "
                         "direction are merged into one bout (default 0.5)")
    ap.add_argument("--min-bout", type=float, default=0.5,
                    help="forward/backward bouts shorter than this (s) are "
                         "relabelled as paused (default 0.5; 0 disables)")
    ap.add_argument("--speed-half-win", type=float, default=0.5,
                    help="half-width (s) of the centroid-velocity window; longer "
                         "averages out the side-to-side wobble (default 0.5)")
    ap.add_argument("--speed-thr", type=float, default=0.02,
                    help="|centroid speed| (body lengths/s) needed to count as "
                         "moving forward/backward (default 0.02)")
    ap.add_argument("--forward-from", choices=["centroid", "median"],
                    default="centroid",
                    help="how to pick the phase-velocity sign that means forward: "
                         "'centroid' = agree with head-directed body motion "
                         "(default), 'median' = reference strain's usual direction")


def prepare(args):
    """
    Load all strains, compute the reference eigenworms, project every worm,
    compute phase and body velocity, calibrate "forward", and label each frame
    forward / backward / paused. Returns a dict (see the end of this function).
    """
    pair = tuple(int(v) - 1 for v in args.pair.split(","))
    n_proj = max(args.n_modes, max(pair) + 1, 2)

    # ---- 1. load, PCA on the reference strain only, project everybody
    strains = {}
    for spec in args.strain:
        name, _, path = spec.partition("=")
        files = collect_files([path])
        if not files:
            raise SystemExit(f"No WCON files found for {name} at {path}")
        print(f"\n== {name}: {len(files)} file(s)")
        strains[name] = load_angles(files, args.n_points, kinematics=True)
    names = list(strains)
    ref = args.ref or names[0]
    if ref not in strains:
        raise SystemExit(f"--ref {ref} is not one of {names}")

    mean, evals, evecs = pca(valid_rows(strains[ref]))
    print(f"\nBasis: eigenworms of {ref} "
          f"({100 * evals[:n_proj].sum() / evals.sum():.1f}% of {ref} variance "
          f"in first {n_proj} modes)")

    # ---- per worm: projection, gap filling, wave and body velocity
    worms = {n: [] for n in names}
    for n in names:
        n_fill = n_tot = 0
        for label, t, ang, kin in strains[n]:
            a = (ang - mean) @ evecs[:, :n_proj]       # real frames only (NaN gaps)
            a_f, filled = fill_short_gaps(t, a, args.max_gap)
            w, r = phase_velocity(t, a_f, pair, args.half_win, args.max_gap)
            v = body_velocity(t, kin, args.speed_half_win, args.max_gap)
            worms[n].append(dict(label=label, t=t, a=a, w_raw=w, r=r, v=v))
            n_fill += filled.sum()
            n_tot += len(t)
        print(f"{n}: bridged {100 * n_fill / n_tot:.1f}% of frames "
              f"(gaps <= {args.max_gap} s)")

    r_ref = np.concatenate([d["r"] for d in worms[ref]])
    r_on = args.min_radius * np.nanmedian(r_ref)
    r_off = args.min_radius_exit * np.nanmedian(r_ref)

    # Which sign of raw phase velocity is "forward"? Eigenworm signs are
    # arbitrary, so calibrate against the body's own motion: on frames where
    # the wave is clearly travelling AND the body is clearly moving, forward
    # body motion (toward the head) should go with forward wave travel.
    w_ref = np.concatenate([d["w_raw"] for d in worms[ref]])
    v_ref = np.concatenate([d["v"] for d in worms[ref]])
    und = np.isfinite(w_ref) & (r_ref >= r_on) & (np.abs(w_ref) > args.thr)
    both = und & np.isfinite(v_ref) & (np.abs(v_ref) > args.speed_thr)
    same = np.mean(np.sign(w_ref[both]) == np.sign(v_ref[both])) if both.any() else np.nan
    sign_centroid = 1.0 if same >= 0.5 else -1.0
    sign_median = 1.0 if np.median(w_ref[und]) > 0 else -1.0
    print(f"\nForward-sign calibration on {ref} ({both.sum()} frames moving and undulating):")
    print(f"  centroid method: wave and body direction agree on "
          f"{100 * max(same, 1 - same):.0f}% of frames with sign {sign_centroid:+.0f}")
    print(f"  median method:   {100 * np.mean(sign_median * w_ref[und] > 0):.0f}% of "
          f"undulating frames go one way, sign {sign_median:+.0f}")
    if sign_centroid != sign_median:
        print("  WARNING: the two methods disagree; check the data before trusting "
              "forward/backward labels")
    fsign = sign_centroid if args.forward_from == "centroid" else sign_median
    print(f"  using {args.forward_from} method: forward = "
          f"{'positive' if fsign > 0 else 'negative'} raw phase velocity")

    # ---- direction labels (hysteresis + bout cleanup), then pool per strain
    per = {}
    for n in names:
        for d in worms[n]:
            d["w"] = fsign * d["w_raw"]
            d["s"] = direction_state(d["w"], d["r"], d["t"], r_on, r_off,
                                     args.thr, args.thr_exit,
                                     args.merge_gap, args.min_bout)
            d["bouts"] = {k: bout_durations(d["s"], d["t"], k) for k in (1, -1)}
            d["m"] = direction_metrics(d["s"], d["w"], d["v"], d["a"][:, 0],
                                       args.speed_thr)
        cat = lambda key: np.concatenate([d[key] for d in worms[n]])
        P = dict(a=np.vstack([d["a"] for d in worms[n]]), w=cat("w"), s=cat("s"),
                 r=cat("r"), v=cat("v"),
                 tracks=[(d["t"], d["a"], d["s"]) for d in worms[n]],
                 bouts={k: np.concatenate([d["bouts"][k] for d in worms[n]])
                        for k in (1, -1)})
        P["m"] = direction_metrics(P["s"], P["w"], P["v"], P["a"][:, 0],
                                   args.speed_thr)
        per[n] = P

    return dict(names=names, ref=ref, strains=strains, mean=mean, evals=evals,
                evecs=evecs, worms=worms, per=per, fsign=fsign, r_on=r_on,
                r_off=r_off, pair=pair, n_proj=n_proj)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--out", default="strain_comparison")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D = prepare(args)
    names, ref, strains = D["names"], D["ref"], D["strains"]
    mean, evals, evecs = D["mean"], D["evals"], D["evecs"]
    worms, per, fsign = D["worms"], D["per"], D["fsign"]
    r_on, r_off, pair, n_proj = D["r_on"], D["r_off"], D["pair"], D["n_proj"]

    # ---- 2. summary statistics
    kmax = min(10, len(evals))
    summary = {}
    for n in names:
        P = per[n]
        X = valid_rows(strains[n])
        P["cap_ref"] = captured_variance(X, mean, evecs, kmax)
        _, ev_own, _ = pca(X)
        P["cap_own"] = np.cumsum(ev_own)[:kmax] / ev_own.sum()
        missing = float(np.mean(~np.isfinite(P["a"]).all(axis=1)))
        bout_med = {DIRS[k]: float(np.median(P["bouts"][k])) if len(P["bouts"][k])
                    else float("nan") for k in (1, -1)}
        summary[n] = dict(
            frames=len(P["s"]), missing_skeleton=missing,
            var_captured_ref=P["cap_ref"].tolist(),
            var_captured_own=P["cap_own"].tolist(),
            metrics=P["m"], median_bout_s=bout_med,
            n_bouts={DIRS[k]: int(len(P["bouts"][k])) for k in (1, -1)},
            per_worm=[dict(label=d["label"], **d["m"],
                           n_bouts_backward=int(len(d["bouts"][-1])),
                           median_bout_backward_s=float(np.median(d["bouts"][-1]))
                           if len(d["bouts"][-1]) else float("nan"))
                      for d in worms[n]])

    def table_row(label, m, bouts_b):
        bb = f"{len(bouts_b):>4} / " + (_num(np.median(bouts_b), '5.2f') + "s"
                                       if len(bouts_b) else "   n/a")
        return (f"{label:>36} {m['frames']:>7} {_pct(m['phase_coverage'])} "
                f"{_pct(m['share_forward'])} {_pct(m['share_backward'])} "
                f"{_pct(m['share_paused'])} {_pct(m['follow_forward'])} "
                f"{_pct(m['follow_backward'])} {_num(m['wave_speed_forward'])} "
                f"{_num(m['wave_speed_backward'])} "
                f"{_num(m['a1_shift_bwd_minus_fwd'], '+6.2f')} {bb}")

    header = (f"{'':>36} {'frames':>7} {'phase':>6} {'fwd':>6} {'bwd':>6} "
              f"{'pause':>6} {'f->f':>6} {'b->b':>6} {'|w|f':>6} {'|w|b':>6} "
              f"{'da1':>6} {'bwd bouts n/med':>15}")
    print("\nPer strain (pooled) and per worm")
    print("  phase = frames with a phase velocity; fwd/bwd/pause = share of those;")
    print("  f->f, b->b = forward/backward wave frames where the body moves that way;")
    print("  |w| = median phase velocity (cycles/s); da1 = median a1 backward - forward")
    print(header)
    for n in names:
        print(table_row(f"[{n}] pooled", per[n]["m"], per[n]["bouts"][-1]))
        for d in worms[n]:
            print(table_row(short_label(d["label"]), d["m"], d["bouts"][-1]))
    print(f"  (n/a = fewer than 30 frames; per-strain variance captured by 4 {ref} modes: "
          + ", ".join(f"{n} {100 * per[n]['cap_ref'][min(3, kmax - 1)]:.1f}%"
                      for n in names) + ")")

    with open(os.path.join(args.out, "per_worm.csv"), "w", newline="") as fh:
        rows = [dict(strain=n, worm=d["label"], **d["m"],
                     n_bouts_backward=len(d["bouts"][-1]),
                     median_bout_backward_s=(float(np.median(d["bouts"][-1]))
                                             if len(d["bouts"][-1]) else ""))
                for n in names for d in worms[n]]
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # ---- figure: per-worm consistency
    panels = [("share_backward", "backward share of phased frames", 100),
              ("follow_backward", "backward wave -> body moves backward (%)", 100),
              ("follow_forward", "forward wave -> body moves forward (%)", 100),
              ("wave_speed_forward", "median |phase vel.| forward (c/s)", 1),
              ("wave_speed_backward", "median |phase vel.| backward (c/s)", 1),
              ("a1_shift_bwd_minus_fwd", "a1 backward - a1 forward (median)", 1)]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 4))
    rng = np.random.default_rng(0)
    for p_, (key, title, scale) in enumerate(panels):
        for c, n in enumerate(names):
            vals = np.array([d["m"][key] for d in worms[n]], float) * scale
            x = c + rng.uniform(-0.12, 0.12, len(vals))
            ax[p_].plot(x, vals, "o", color=f"C{c}", alpha=0.8)
            ax[p_].hlines(per[n]["m"][key] * scale, c - 0.3, c + 0.3, color="k")
        ax[p_].set(xticks=range(len(names)), xticklabels=names, title=title,
                   xlim=(-0.6, len(names) - 0.4))
        ax[p_].title.set_fontsize(9)
        ax[p_].grid(alpha=0.3, axis="y")
    fig.suptitle("Per worm (dots) vs pooled (bar); missing dot = too few frames",
                 fontsize=10)
    fig.tight_layout()
    p4 = os.path.join(args.out, "per_worm.png")
    fig.savefig(p4, dpi=130)

    # ---- figure: wave direction vs body direction
    vl = np.nanpercentile(np.abs(np.concatenate([per[n]["v"] for n in names])), 99.5)
    wl = np.nanpercentile(np.abs(np.concatenate([per[n]["w"] for n in names])), 99.5)
    fig, ax = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4.8), squeeze=False)
    for c, n in enumerate(names):
        P = per[n]
        ok = np.isfinite(P["w"]) & np.isfinite(P["v"]) & (P["r"] >= r_on)
        a_ = ax[0, c]
        a_.hist2d(P["w"][ok], P["v"][ok], bins=120, range=[[-wl, wl], [-vl, vl]],
                  cmap="viridis", norm=LogNorm())
        a_.axhline(0, color="w", lw=0.6)
        a_.axvline(0, color="w", lw=0.6)
        a_.set(xlabel="wave phase velocity (cycles/s, + = forward)",
               ylabel="centroid velocity toward head (body lengths/s)",
               title=f"{n}: wave vs body direction\n"
                     f"agree on {100*P['m']['wave_body_agreement']:.0f}% of "
                     "moving, undulating frames")
    fig.tight_layout()
    p0 = os.path.join(args.out, "wave_vs_body_direction.png")
    fig.savefig(p0, dpi=130)

    # ---- figure: posture-space and phase-velocity distributions
    A_pool = np.vstack([per[n]["a"] for n in names])
    lims = [np.nanpercentile(A_pool[:, m], [0.5, 99.5]) for m in range(n_proj)]
    i, j = pair

    fig, ax = plt.subplots(len(names), 4, figsize=(18, 4.2 * len(names)),
                           squeeze=False)
    for row, n in enumerate(names):
        P = per[n]
        m = P["m"]
        a = P["a"][np.isfinite(P["a"]).all(axis=1)]
        ax[row, 0].hist2d(a[:, 0], a[:, 1], bins=100, range=[lims[0], lims[1]],
                          density=True, cmap="viridis")
        ax[row, 0].set(xlabel="a1 (whole-body bend)", ylabel="a2",
                       title=f"{n}: a1 vs a2")
        if (i, j) != (0, 1):
            ax[row, 1].hist2d(a[:, i], a[:, j], bins=100, range=[lims[i], lims[j]],
                              density=True, cmap="viridis")
            ax[row, 1].set(xlabel=f"a{i+1}", ylabel=f"a{j+1}", aspect="equal",
                           title=f"{n}: body-wave plane (ring = crawling)")
        else:
            ax[row, 1].axis("off")

        und = np.isfinite(P["w"]) & (P["r"] >= r_on)
        ax[row, 2].hist(P["w"][und], bins=np.linspace(-wl, wl, 121), color="0.4",
                        density=True)
        for x in (-args.thr, args.thr):
            ax[row, 2].axvline(x, color="k", ls=":", lw=0.8)
        ax[row, 2].set(xlabel="phase velocity (cycles/s, + = forward)",
                       ylabel="density",
                       title=f"{n} (of phased frames): fwd {100*m['share_forward']:.0f}%  "
                             f"bwd {100*m['share_backward']:.0f}%  "
                             f"paused {100*m['share_paused']:.0f}%")

        bins = np.linspace(*lims[0], 80)
        for k in (1, -1):
            sel = (P["s"] == k) & np.isfinite(P["a"][:, 0])
            if sel.sum() > 10:
                ax[row, 3].hist(P["a"][sel, 0], bins=bins, histtype="step",
                                density=True, lw=1.5, color=COLORS[DIRS[k]],
                                label=f"{DIRS[k]} (n={sel.sum()})")
        ax[row, 3].set(xlabel="a1 (whole-body bend)", ylabel="density",
                       title=f"{n}: body bend while crawling")
        ax[row, 3].legend(fontsize=8)
    fig.tight_layout()
    p1 = os.path.join(args.out, "posture_and_phase_velocity.png")
    fig.savefig(p1, dpi=130)

    # ---- figure: variance captured, time budget, bout durations
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ks = np.arange(1, kmax + 1)
    for c, n in enumerate(names):
        col = f"C{c}"
        ax[0].plot(ks, 100 * per[n]["cap_ref"], "o-", color=col,
                   label=f"{n}, {ref} basis")
        ax[0].plot(ks, 100 * per[n]["cap_own"], "x--", color=col,
                   label=f"{n}, own PCA")
    ax[0].set(xlabel="number of modes k", ylabel="% variance captured",
              title=f"Variance captured by {ref} eigenworms", xticks=ks)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    bottom = np.zeros(len(names))
    for key in ("forward", "backward", "paused", "no phase"):
        vals = np.array([per[n]["m"][f"frac_all_{key}"] for n in names]) * 100
        ax[1].bar(names, vals, bottom=bottom, color=COLORS[key], label=key)
        bottom += vals
    ax[1].set(ylabel="% of all frames", title="Time budget")
    ax[1].legend(fontsize=8)

    for c, n in enumerate(names):
        for k, ls in ((1, "--"), (-1, "-")):
            b = np.sort(per[n]["bouts"][k])
            if len(b):
                ax[2].step(b, np.arange(1, len(b) + 1) / len(b), where="post",
                           color=f"C{c}", ls=ls, label=f"{n} {DIRS[k]} (n={len(b)})")
    ax[2].set(xscale="log", xlabel="bout duration (s)", ylabel="cumulative fraction",
              title=f"Bout durations (solid = backward; min {args.min_bout} s)")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3, which="both")
    fig.tight_layout()
    p2 = os.path.join(args.out, "variance_and_time_budget.png")
    fig.savefig(p2, dpi=130)

    # ---- 3. linear dynamics per strain and direction
    nm = args.n_modes
    conds = [("forward", 1), ("backward", -1), ("all", None)]
    fits = {n: {c: fit_linear_dynamics(per[n]["tracks"], nm, k) for c, k in conds}
            for n in names}
    print(f"\nLinear dynamics  da/dt = A a + c  (A in 1/s) on modes 1..{nm}")
    print("  rotation = (A[j,i] - A[i,j]) / 2 / 2pi for the wave pair: the "
          "model's own body-wave frequency (cycles/s, + = forward)")
    vmax = max((np.abs(f["A"]).max() for fs in fits.values() for f in fs.values() if f),
               default=1.0)
    im = None
    fig, ax = plt.subplots(len(names), len(conds),
                           figsize=(4.6 * len(conds), 4.0 * len(names)), squeeze=False)
    for row, n in enumerate(names):
        summary[n]["dynamics"] = {}
        for col, (c, _) in enumerate(conds):
            f = fits[n][c]
            a_ = ax[row, col]
            if f is None:
                a_.axis("off")
                a_.set_title(f"{n} / {c}: too few frames")
                print(f"  {n:>8} {c:>8}: too few consecutive frames to fit")
                summary[n]["dynamics"][c] = None
                continue
            A = f["A"]
            rot = float("nan")
            if max(pair) < nm:
                rot = fsign * (A[j, i] - A[i, j]) / 2 / (2 * np.pi)
            osc = f["lam"][np.abs(f["lam"].imag) > 1e-9]
            lead = osc[np.argmax(osc.real)] if len(osc) else None
            damp = float(lead.real) if lead is not None else float("nan")
            freq = float(abs(lead.imag) / (2 * np.pi)) if lead is not None else float("nan")
            print(f"  {n:>8} {c:>8}: n={f['n']:>7}  R^2={f['r2']:.3f}  "
                  f"rotation={rot:+.3f} c/s  slowest oscillation: "
                  f"{freq:.3f} c/s, decay {damp:+.3f} /s")
            summary[n]["dynamics"][c] = dict(n=f["n"], r2=float(f["r2"]),
                                             A=A.tolist(), c=f["c"].tolist(),
                                             rotation_cps=float(rot),
                                             osc_freq_cps=freq, osc_decay_per_s=damp)
            im = a_.imshow(A, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            for (r_, q), val in np.ndenumerate(A):
                a_.text(q, r_, f"{val:.2f}", ha="center", va="center", fontsize=7)
            lab = [f"a{m_+1}" for m_ in range(nm)]
            a_.set(xticks=range(nm), yticks=range(nm), xticklabels=lab,
                   yticklabels=[f"d{l}" for l in lab])
            a_.set_title(f"{n} / {c}\nn={f['n']}, R²={f['r2']:.2f}, "
                         f"rotation {rot:+.2f} c/s", fontsize=9)
    if im is not None:
        fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6, label="A (1/s)")
    p3 = os.path.join(args.out, "linear_dynamics.png")
    fig.savefig(p3, dpi=130)

    settings = {k: getattr(args, k) for k in
                ("half_win", "max_gap", "thr", "thr_exit", "min_radius",
                 "min_radius_exit", "merge_gap", "min_bout", "speed_half_win",
                 "speed_thr", "forward_from")}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(dict(reference=ref, pair=[p + 1 for p in pair], settings=settings,
                       forward_sign=fsign, r_on=float(r_on), r_off=float(r_off),
                       strains=summary), fh, indent=2)
    print(f"\nSaved {p0}\n      {p1}\n      {p2}\n      {p3}\n      {p4}\n      "
          f"{os.path.join(args.out, 'per_worm.csv')}\n      "
          f"{os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
