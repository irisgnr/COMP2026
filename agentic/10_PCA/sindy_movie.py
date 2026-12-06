#!/usr/bin/env python3
"""
Movie of a worm driven by a SINDy model next to a real worm.

  left   the real worm: raw tracked skeleton in lab coordinates (micrometres),
         with its centroid trail and current state (forward/backward/paused)
  middle the simulated worm: the SINDy model (fitted exactly as in
         sindy_dynamics.py) is integrated from the real worm's posture at the
         start time; amplitudes a1..a4 -> tangent angles -> midline
  right  the body-wave plane (a2, a3 by default): data cloud, real trail and
         simulated trail

How does the simulated worm move across the plate? The SINDy model only
describes posture. Its translation and rotation come from resistive force
theory (RFT): each bit of body feels drag  f = -(C_t v_t + C_n v_n)  with
C_n / C_t = --drag-ratio, and the body moves so the total force and torque
are zero (no inertia). Crawling on agar has a large ratio (the body slides
much more easily along itself than sideways); in water it is about 1.5. The
script prints the speed RFT predicts from the real worm's own postures next
to the real worm's measured speed, so you can see whether the ratio is
reasonable before reading anything into the simulated worm's speed.

The simulated worm starts on top of the real worm (same position,
orientation and ventral side), so both panels share coordinates and scale.

Usage:
  python sindy_movie.py --strain N2=WT_worm_data
  python sindy_movie.py --strain N2=WT_worm_data --strain unc-4=unc-4_worm_data \\
      --model unc-4/backward --duration 8 --out sindy_results/unc4_backward.mp4

MP4 needs ffmpeg on the PATH; otherwise a GIF is written instead.
Requires: numpy, matplotlib, worms_pca.py, compare_strains.py, sindy_dynamics.py.
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from compare_strains import DIRS, _segments, add_common_args, fill_short_gaps, prepare
from sindy_dynamics import add_sindy_args, fit_one, make_terms, simulate, smooth_runs
from worms_pca import angles_to_xy, collect_files, load_tracks, read_wcon


# ---------------------------------------------------------------- geometry

def rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def resample(x, y, n):
    """Resample a skeleton to n points by arc length -> (n, 2), or None."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or len(x) < 3:
        return None
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    if s[-1] <= 0:
        return None
    s_new = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(s_new, s, x), np.interp(s_new, s, y)])


def shapes_from_modes(A, mean, evecs, sign, length):
    """Mode amplitudes (T, k) -> body-frame midlines (T, n_points, 2), head first."""
    theta = sign * (mean + A @ evecs[:, :A.shape[1]].T)
    x, y = angles_to_xy(theta)
    return length * np.stack([x, y], axis=-1)


# ---------------------------------------------------------------- RFT

def rft_step(P0, P1, dt, K):
    """
    Rigid-body velocity (U in the body frame, Omega) that makes the total drag
    force and torque zero while the shape changes from P0 to P1 in time dt.
    Drag per unit length: tangential coefficient 1, normal coefficient K.
    """
    Pm = 0.5 * (P0 + P1)
    u = (P1 - P0) / dt
    tg = np.gradient(Pm, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nr = np.column_stack([-tg[:, 1], tg[:, 0]])

    def drag(v):
        return ((v * tg).sum(1, keepdims=True) * tg
                + K * (v * nr).sum(1, keepdims=True) * nr)

    n = len(Pm)
    basis = [np.tile([1.0, 0.0], (n, 1)), np.tile([0.0, 1.0], (n, 1)),
             np.column_stack([-Pm[:, 1], Pm[:, 0]])]   # x, y translation, rotation
    Db = [drag(b) for b in basis]
    M = np.array([[(basis[r] * Db[c]).sum() for c in range(3)] for r in range(3)])
    du = drag(u)
    rhs = -np.array([(basis[r] * du).sum() for r in range(3)])
    sol = np.linalg.solve(M, rhs)
    return sol[:2], sol[2]


def rft_locomotion(P, dt, K, x0, phi0):
    """
    Body-frame midlines P (T, N, 2) -> lab-frame midlines (T, N, 2) and
    centroid path (T, 2). The pose is held through frames with NaN shapes.
    """
    T = len(P)
    lab = np.full(P.shape, np.nan)
    cen = np.full((T, 2), np.nan)
    X, phi = np.array(x0, float), float(phi0)
    ok = np.isfinite(P).all(axis=(1, 2))
    cen[0] = X
    if ok[0]:
        lab[0] = P[0] @ rot(phi).T + X
    for k in range(T - 1):
        if ok[k] and ok[k + 1] and dt[k] > 0:
            U, om = rft_step(P[k], P[k + 1], dt[k], K)
            X = X + rot(phi + 0.5 * om * dt[k]) @ U * dt[k]
            phi += om * dt[k]
        cen[k + 1] = X
        if ok[k + 1]:
            lab[k + 1] = P[k + 1] @ rot(phi).T + X
    return lab, cen


# ---------------------------------------------------------------- helpers

def pick_bout(wl, cand, d, min_dur):
    """
    A typical bout in direction d from the worms `cand`: among bouts lasting
    >= min_dur s (or the 5 longest, if none is that long), the one whose
    median wave speed is closest to the median over all bouts.
    Returns (duration, worm index, start index, median wave speed) or None.
    """
    bouts = []
    for q in cand:
        wd = wl[q]
        vals, st, en = _segments(wd["s"])
        for v, s0, e0 in zip(vals, st, en):
            if v == d:
                w = np.abs(wd["w"][s0:e0])
                sp = np.nanmedian(w) if np.isfinite(w).any() else np.nan
                bouts.append((wd["t"][e0 - 1] - wd["t"][s0], q, s0, sp))
    if not bouts:
        return None
    pool = [b for b in bouts if b[0] >= min_dur] or sorted(bouts, key=lambda b: -b[0])[:5]
    typical = np.nanmedian([b[3] for b in bouts])
    return min(pool, key=lambda b: abs(b[3] - typical) if np.isfinite(b[3]) else np.inf)


def state_name(v):
    try:
        return DIRS.get(int(v), "?")
    except (TypeError, ValueError):
        return "?"


def net_speed(cen, head_dir, duration, length):
    """Net displacement / time along the initial head direction (body lengths/s)."""
    ok = np.isfinite(cen).all(axis=1)
    if ok.sum() < 2 or not np.isfinite(head_dir).all():
        return np.nan
    c = cen[ok]
    return float((c[-1] - c[0]) @ head_dir) / duration / length


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    add_sindy_args(ap)
    ap.add_argument("--model", help="STRAIN/DIRECTION of the SINDy model, e.g. "
                    "unc-4/backward (default: reference strain / forward)")
    ap.add_argument("--real-strain", help="strain of the real worm shown "
                    "(default: the model's strain)")
    ap.add_argument("--worm", help="real worm: 1-based index within its strain, or "
                    "part of its file name (default: any worm)")
    ap.add_argument("--start", type=float, help="start time in seconds from the start "
                    "of that worm's recording (default: start of a typical bout in "
                    "the model's direction, see --min-show)")
    ap.add_argument("--min-show", type=float, default=3.0,
                    help="the default bout is the one, among bouts at least this long "
                         "(s), whose wave speed is closest to the median bout's "
                         "(default 3)")
    ap.add_argument("--duration", type=float,
                    help="seconds (default: the length of the chosen bout, or 10 s "
                         "with --start)")
    ap.add_argument("--fps", type=int, default=20, help="video frame rate (default 20)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed, 2 = twice real time (default 1)")
    ap.add_argument("--drag-ratio", type=float, default=10.0,
                    help="RFT normal/tangential drag ratio C_n/C_t (default 10)")
    ap.add_argument("--trail", type=float,
                    help="seconds of trail in the wave-plane panel (default: all)")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--out", default=os.path.join("sindy_results", "worm_movie.mp4"))
    args = ap.parse_args()

    D = prepare(args)
    names, ref, pair = D["names"], D["ref"], D["pair"]
    nm = args.n_modes
    if max(pair) >= nm:
        raise SystemExit(f"wave pair {[p + 1 for p in pair]} is outside modes 1..{nm}")

    # ---- the model
    strain, _, dname = (args.model or f"{ref}/forward").partition("/")
    dname = dname or "forward"
    if strain not in names:
        raise SystemExit(f"--model strain {strain!r} is not one of {names}")
    if dname not in ("forward", "backward"):
        raise SystemExit("--model direction must be forward or backward")
    d = 1 if dname == "forward" else -1
    terms = make_terms(nm, args.degree)
    lambdas = [float(v) for v in args.lambdas.split(",")]
    print(f"\nFitting the SINDy model for {strain} / {dname} ...")
    R = fit_one(D["worms"][strain], d, nm, terms, lambdas, args)
    if R is None:
        raise SystemExit(f"{strain} / {dname}: fewer than {args.min_samples} frames")

    # ---- the real worm and start time
    rs = args.real_strain or strain
    if rs not in names:
        raise SystemExit(f"--real-strain {rs!r} is not one of {names}")
    wl = D["worms"][rs]
    if args.worm is None:
        cand = range(len(wl))
    elif args.worm.isdigit():
        if not 1 <= int(args.worm) <= len(wl):
            raise SystemExit(f"--worm must be 1..{len(wl)}")
        cand = [int(args.worm) - 1]
    else:
        cand = [q for q, wd in enumerate(wl) if args.worm in wd["label"]]
        if not cand:
            raise SystemExit(f"no {rs} worm matches {args.worm!r}")
        cand = cand[:1]
    if args.start is None:
        b = pick_bout(wl, cand, d, args.min_show)
        if b is None:
            raise SystemExit(f"no {dname} bouts in the chosen {rs} worm(s); give --start")
        dur, wi, s0, sp = b
        t_start = wl[wi]["t"][s0]
        if args.duration is None:
            args.duration = max(dur, 1.0)
        print(f"Real worm: {rs} #{wi + 1} {wl[wi]['label']}\n  a typical {dname} bout: "
              f"{dur:.1f} s long, median wave speed {sp:.3f} cycles/s")
    else:
        wi = cand[0]
        t_start = wl[wi]["t"][0] + args.start
        print(f"Real worm: {rs} #{wi + 1} {wl[wi]['label']}")
    if args.duration is None:
        args.duration = 10.0
    if args.trail is None:
        args.trail = args.duration
    wd = wl[wi]
    t = wd["t"]

    a_f, _ = fill_short_gaps(t, wd["a"][:, :nm], args.max_gap)
    a_s = smooth_runs(t, a_f, args.smooth, args.max_gap)
    i0 = int(np.searchsorted(t, t_start))
    while i0 < len(t) and not np.isfinite(a_s[i0]).all():
        i0 += 1
    if i0 >= len(t):
        raise SystemExit("no usable posture at or after the start time")
    t_start = t[i0]
    i1 = int(np.searchsorted(t, t_start + args.duration, side="right"))
    print(f"  window {t_start - t[0]:.1f}-{t_start - t[0] + args.duration:.1f} s "
          f"of the recording")

    # raw lab-frame skeletons (not kept by prepare): reload this worm's file
    fname, _, wid = wd["label"].rpartition(":")
    spec = dict(s.partition("=")[::2] for s in args.strain)
    path = next(p for p in collect_files([spec[rs]]) if os.path.basename(p) == fname)
    _, frames, vsign = load_tracks(read_wcon(path))[wid]
    cen_real, head_real, len_real = D["strains"][rs][wi][3]

    n_pts = args.n_points
    k_ref = next((k for k in range(i0, i1) if frames[k] is not None
                  and resample(*frames[k], n_pts) is not None), None)
    if k_ref is None:
        raise SystemExit("no complete skeleton in the window")
    Q = resample(*frames[k_ref], n_pts)
    sign = vsign[k_ref] if np.isfinite(vsign[k_ref]) else 1.0
    L = float(np.nanmedian(len_real[i0:i1]))

    # ---- simulate the model, place it on the real worm, move it with RFT
    dt_sim = 1 / 60
    n_sim = int(np.ceil(args.duration / dt_sim))
    A = simulate(R["models"], terms, a_s[i0], dt_sim, n_sim, 5 * np.abs(R["X"]).max())
    # Stop the model once any mode leaves the range seen in real worms: past
    # that point it is extrapolating (a cubic model is usually blowing up), and
    # the fast, unphysical posture changes would drag the RFT worm around.
    lim = 1.2 * np.percentile(np.abs(R["X"]), 99.9, axis=0)
    inside = np.isfinite(A).all(axis=1) & (np.abs(A) <= lim).all(axis=1)
    inside[0] = True                     # the start is a real posture
    alive = np.cumprod(inside).astype(bool)
    A[~alive] = np.nan
    t_div = None if alive.all() else (alive.sum() - 1) * dt_sim
    P = shapes_from_modes(A, D["mean"], D["evecs"], sign, L)

    Qc = Q - Q.mean(axis=0)
    P0 = P[0]
    phi0 = np.arctan2((P0[:, 0] * Qc[:, 1] - P0[:, 1] * Qc[:, 0]).sum(),
                      (P0 * Qc).sum())          # best rotation of P0 onto Q
    x0 = Q.mean(axis=0)
    K = args.drag_ratio
    lab_sim, cen_sim = rft_locomotion(P, np.full(n_sim, dt_sim), K, x0, phi0)

    # ---- speed check: real worm vs RFT on its own postures vs the model
    head0 = head_real[k_ref]
    P_real = shapes_from_modes(a_s[i0:i1], D["mean"], D["evecs"], sign, L)
    _, cen_rft_real = rft_locomotion(P_real, np.diff(t[i0:i1]), K, x0, phi0)
    span = t[i1 - 1] - t[i0]
    v_real = net_speed(cen_real[i0:i1], head0, span, L)
    v_rft_real = net_speed(cen_rft_real, head0, span, L)
    t_alive = (alive.sum() - 1) * dt_sim
    v_sim = net_speed(cen_sim[alive], head0, t_alive, L) if t_alive > 0 else np.nan
    print(f"\nNet speed along the initial head direction (body lengths/s, + = toward head),"
          f" drag ratio {K:g}:\n"
          f"  real worm (tracked centroid)       {v_real:+.3f}\n"
          f"  RFT applied to the real postures   {v_rft_real:+.3f}\n"
          f"  SINDy model + RFT                  {v_sim:+.3f}")
    if t_div is not None:
        print(f"  (the model left the range of real postures after {t_div:.1f} s and "
              f"the simulated worm stops there; this model is unstable from this "
              f"start, see 'Long-run behaviour' in equations.txt)")
    if np.isfinite(v_real) and np.isfinite(v_rft_real) and abs(v_real) > 0.01:
        print(f"  RFT/real speed ratio {v_rft_real / v_real:.2f}: if far from 1, "
              f"try another --drag-ratio before comparing speeds")

    # ---- frame bookkeeping
    n_frames = int(args.duration * args.fps / args.speed) + 1
    taus = np.arange(n_frames) * args.speed / args.fps
    dt_med = np.nanmedian(np.diff(t))

    def real_index(tau):
        tt = t_start + tau
        k = int(np.clip(np.searchsorted(t, tt), 1, len(t) - 1))
        k = k - 1 if abs(t[k - 1] - tt) <= abs(t[k] - tt) else k
        return k if abs(t[k] - tt) <= 1.5 * dt_med else None

    # ---- shared view: both panels show the same region of the plate, so the
    # simulated worm starts exactly where the real one is (marked x)
    real_pts = np.vstack([np.column_stack(frames[k]) for k in range(i0, i1)
                          if frames[k] is not None])
    pts = np.vstack([real_pts, lab_sim[alive].reshape(-1, 2)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    half = (hi - lo).max() / 2 + 0.25 * L
    boxes = [(lo, hi)] * 2
    bar = max(100.0, round(L / 2, -2))

    col_sim = f"C{names.index(strain)}"
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4),
                            gridspec_kw=dict(width_ratios=[1, 1, 0.85]))
    titles = [f"real {rs} worm ({wd['label'].split('.wcon')[0][:38]})",
              f"SINDy model: {strain} {dname} + RFT (C_n/C_t = {K:g})"]
    art = []
    for ax, (lo, hi), title, col in zip(axs[:2], boxes, titles, ("0.25", col_sim)):
        c = (lo + hi) / 2
        ax.set(xlim=(c[0] - half, c[0] + half), ylim=(c[1] - half, c[1] + half),
               aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, fontsize=9)
        ax.plot([c[0] - half * 0.9, c[0] - half * 0.9 + bar],
                [c[1] - half * 0.9] * 2, "k-", lw=2)
        ax.text(c[0] - half * 0.9 + bar / 2, c[1] - half * 0.86, f"{bar:.0f} µm",
                ha="center", fontsize=8)
        trail, = ax.plot([], [], color=col, lw=1, alpha=0.5)
        body, = ax.plot([], [], color=col, lw=7, alpha=0.85, solid_capstyle="round")
        head, = ax.plot([], [], "o", color="crimson", ms=6)
        txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=9)
        ax.plot(*x0, "x", color="0.5", ms=7)
        art.append((trail, body, head, txt))

    i, j = pair
    axp = axs[2]
    cloud = R["X"][:: max(1, len(R["X"]) // 4000)]
    axp.plot(cloud[:, i], cloud[:, j], ".", color="0.85", ms=2, zorder=0,
             label=f"{strain} {dname} data")
    lim = np.percentile(np.abs(cloud[:, [i, j]]), 99.5) * 1.15
    axp.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
            xlabel=f"a{i + 1}", ylabel=f"a{j + 1}")
    axp.set_title("body-wave plane", fontsize=9)
    ph_other, = axp.plot([], [], color="0.55", lw=1, ls=(0, (3, 2)),
                         label="real worm, other states")
    ph_real, = axp.plot([], [], color="0.15", lw=1.8, label=f"real worm, {dname}")
    ph_sim, = axp.plot([], [], color=col_sim, lw=1.5, label="model")
    dot_real, = axp.plot([], [], "o", color="0.25", ms=6)
    dot_sim, = axp.plot([], [], "o", color=col_sim, ms=6)
    axp.legend(fontsize=7, loc="upper right")
    clock = fig.text(0.5, 0.02, "", ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    n_trail_sim = int(args.trail / dt_sim)

    def update(f):
        tau = taus[f]
        # real worm
        trail, body, head, txt = art[0]
        k = real_index(tau)
        kk = min(int(np.searchsorted(t, t_start + tau, side="right")), i1)
        c = cen_real[i0:kk]
        trail.set_data(c[:, 0], c[:, 1])
        if k is not None and frames[k] is not None:
            x, y = frames[k]
            body.set_data(x, y)
            head.set_data([x[0]], [y[0]])
            txt.set_text(state_name(wd["s"][k]))
        else:
            body.set_data([], [])
            head.set_data([], [])
            txt.set_text("no skeleton")
        # model worm
        trail, body, head, txt = art[1]
        ks = min(int(round(tau / dt_sim)), n_sim)
        last = ks if alive[ks] else int(np.flatnonzero(alive)[-1])
        trail.set_data(cen_sim[:last + 1, 0], cen_sim[:last + 1, 1])
        body.set_data(lab_sim[last, :, 0], lab_sim[last, :, 1])
        head.set_data([lab_sim[last, 0, 0]], [lab_sim[last, 0, 1]])
        if alive[ks]:
            txt.set_text("")
        else:
            body.set_color("0.6")
            txt.set_text(f"model left the range of real\npostures at {t_div:.1f} s")
        # wave plane
        keep = t[i0:kk] >= t_start + tau - args.trail
        rk = a_s[i0:kk][keep]
        on = wd["s"][i0:kk][keep] == d             # frames in the model's direction
        off = ~on
        off[1:] |= ~on[:-1]                          # overlap by a frame so the
        off[:-1] |= ~on[1:]                          # two styles join up
        ph_real.set_data(np.where(on, rk[:, i], np.nan), np.where(on, rk[:, j], np.nan))
        ph_other.set_data(np.where(off, rk[:, i], np.nan),
                          np.where(off, rk[:, j], np.nan))
        if len(rk) and np.isfinite(rk[-1]).all():
            dot_real.set_data([rk[-1, i]], [rk[-1, j]])
        sk = A[max(0, last - n_trail_sim):last + 1]
        ph_sim.set_data(sk[:, i], sk[:, j])
        dot_sim.set_data([A[last, i]], [A[last, j]])
        clock.set_text(f"t = {tau:4.1f} s" + (f"   ({args.speed:g}x)" if args.speed != 1 else ""))
        return []

    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if out.lower().endswith(".mp4") and not animation.writers.is_available("ffmpeg"):
        out = os.path.splitext(out)[0] + ".gif"
        print("\nffmpeg not found: writing a GIF instead")
    writer = (animation.FFMpegWriter(fps=args.fps, bitrate=3000)
              if out.lower().endswith(".mp4") else animation.PillowWriter(fps=args.fps))
    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / args.fps)
    print(f"\nRendering {n_frames} frames ...")
    ani.save(out, writer=writer, dpi=args.dpi)
    still = os.path.splitext(out)[0] + "_last_frame.png"
    update(n_frames - 1)
    fig.savefig(still, dpi=130)
    print(f"Saved {out}\n      {still}")


if __name__ == "__main__":
    main()
