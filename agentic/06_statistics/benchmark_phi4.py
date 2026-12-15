"""
Step 1 + 2: BlackJAX MCLMC on 2D lattice phi^4, cross-checked against the
NumPy sampler in mclmc.py, and benchmarked against NumPyro NUTS with the
paper's metric (Robnik & Seljak, arXiv:2303.18221, Sec. VII).

Metric (same as mclmc.ess_per_grad):
    b2^2(n) = mean_k [ (<|phi~_k|^2>_n - truth_k) / truth_k ]^2
where <.>_n is the running average after n samples. We average b2^2 over
independent chains, find the first sample where b2 < 0.1, and report
    ESS per gradient = (2 / 0.1^2) / (gradient evaluations up to that point),
counting the warmup/tuning gradients too.

Ground truth: exact for the free field (lam = 0, m2 > 0); for interacting
lam, a long multi-chain NUTS run (asymptotically unbiased, independent of
MCLMC's tuning). Its relative error per mode should be ~1%, well below 0.1.

Usage (in the `mclmc` conda env):
    python benchmark_phi4.py            # full run
    python benchmark_phi4.py --quick    # smaller, for a smoke test
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import blackjax
from blackjax.mcmc.integrators import isokinetic_mclachlan
from numpyro.infer import MCMC, NUTS

from mclmc import (MCLMC, make_action, make_phi4, free_field_power_exact,
                   integrated_autocorr_time)

B2_TARGET = 0.1


# ----------------------------------------------------------------------------
# Observables and metric
# ----------------------------------------------------------------------------
def power_spectrum_jax(x, Lsize):
    return jnp.abs(jnp.fft.fft2(x.reshape(Lsize, Lsize))) ** 2 / Lsize**2


def b2_curve(power_samples, truth):
    """power_samples: (chains, n, L, L). Returns b2(n), averaged over chains."""
    n = power_samples.shape[1]
    running = np.cumsum(power_samples, axis=1) / np.arange(1, n + 1)[None, :, None, None]
    rel2 = ((running - truth) / truth) ** 2
    return np.sqrt(rel2.mean(axis=(2, 3)).mean(axis=0))


def b2sq_chain(power, truth):
    """One chain, power: (n, L, L) -> b2^2(n). Memory O(n L^2) per chain only."""
    n = power.shape[0]
    running = np.cumsum(power, axis=0) / np.arange(1, n + 1)[:, None, None]
    return (((running - truth) / truth) ** 2).mean(axis=(1, 2))


def ess_per_grad_from_curve(b2, grads_cum, warmup_grads):
    """grads_cum[i] = gradients spent on samples 0..i (per chain, averaged)."""
    hit = np.nonzero(b2 < B2_TARGET)[0]
    hit = hit[hit > 10]
    if hit.size == 0:
        return np.nan, np.nan
    i = hit[0]
    ess = 2 / B2_TARGET**2
    return ess / (warmup_grads + grads_cum[i]), ess / grads_cum[i]


# ----------------------------------------------------------------------------
# BlackJAX MCLMC
# ----------------------------------------------------------------------------
def run_mclmc_blackjax(logdensity, x0, key, n_samples, Lsize, truth, n_tune=2000,
                       desired_energy_var=5e-4, precond=False):
    """One chain. Tuning: BlackJAX's three-stage scheme (eps from energy
    variance, then L from the ESS). BlackJAX spends frac_tune1+2+3 = 30% of
    its `num_steps` argument on tuning; we pass a fixed n_tune so the tuning
    cost (~600 steps) does not scale with the number of samples requested.
    b2^2 against `truth` is accumulated inside the scan, so memory does not
    grow with n_samples x L^2."""
    init_key, tune_key, run_key = jax.random.split(key, 3)
    state = blackjax.mcmc.mclmc.init(x0, logdensity, init_key)
    kernel = blackjax.mcmc.mclmc.build_kernel(integrator=isokinetic_mclachlan)
    state, params, n_tune_steps = blackjax.mclmc_find_L_and_step_size(
        mclmc_kernel=kernel, num_steps=n_tune, state=state, rng_key=tune_key,
        logdensity_fn=logdensity, desired_energy_var=desired_energy_var,
        diagonal_preconditioning=precond)

    alg = blackjax.mclmc(logdensity, L=params.L, step_size=params.step_size,
                         inverse_mass_matrix=params.inverse_mass_matrix)

    truth_j = jnp.asarray(truth)

    @jax.jit
    def sample(state, key):
        def body(carry, k):
            st, acc, i = carry
            st, info = alg.step(k, st)
            acc = acc + power_spectrum_jax(st.position, Lsize)
            b2sq = jnp.mean(((acc / i - truth_j) / truth_j) ** 2)
            return (st, acc, i + 1), (b2sq, info.energy_change)
        init = (state, jnp.zeros((Lsize, Lsize)), 1.0)
        return jax.lax.scan(body, init, jax.random.split(key, n_samples))

    (state, _, _), (b2sq, dE) = sample(state, run_key)
    d = x0.size
    return {
        "b2sq": np.asarray(b2sq),
        "eps": float(params.step_size), "L": float(params.L),
        "energy_var": float(jnp.mean(dE**2) / d),
        # McLachlan / minimal-norm: 2 gradient evaluations per step
        "tune_grads": 2 * n_tune_steps,
        "grads_cum": 2 * np.arange(1, n_samples + 1),
        "x": np.asarray(state.position),
    }


def mclmc_blackjax_ess(logdensity, Lsize, truth, key, n_chains, n_samples, **kw):
    d = Lsize**2
    runs = []
    for c, k in enumerate(jax.random.split(key, n_chains)):
        x0 = jax.random.normal(jax.random.fold_in(k, 1), (d,))
        runs.append(run_mclmc_blackjax(logdensity, x0, k, n_samples, Lsize, truth, **kw))
    b2 = np.sqrt(np.mean([r["b2sq"] for r in runs], axis=0))
    ess, n = ess_per_grad_from_curve(b2, runs[0]["grads_cum"],
                                     np.mean([r["tune_grads"] for r in runs]))
    return ess, n, runs, b2


# ----------------------------------------------------------------------------
# NumPyro NUTS
# ----------------------------------------------------------------------------
def run_nuts(Lsize, lam, m2, key, n_chains, n_warmup, n_samples, truth=None,
             batch=4, thinning=1):
    """NUTS chains, vectorized in batches of `batch` (memory). Gradient count =
    num_steps (leapfrog steps), warmup included.
    truth=None: reference mode, returns the mean power spectrum plus a
        rough relative error of its k=0 mode (the slowest one).
    truth given: returns per-chain b2^2 curves."""
    d = Lsize**2
    ps = jax.jit(jax.vmap(lambda v: power_spectrum_jax(v, Lsize)))
    psum, count, warm, steps_all, b2sq, p0_series = 0.0, 0, [], [], [], []
    for b, kb in enumerate(jax.random.split(key, -(-n_chains // batch))):
        nb = min(batch, n_chains - b * batch)
        mcmc = MCMC(NUTS(potential_fn=make_action(Lsize, lam, m2)),
                    num_warmup=n_warmup, num_samples=n_samples, num_chains=nb,
                    thinning=thinning, chain_method="vectorized", progress_bar=False)
        k_init, k_warm = jax.random.split(kb)
        mcmc.warmup(k_warm, init_params=jax.random.normal(k_init, (nb, d)),
                    collect_warmup=True, extra_fields=("num_steps",))
        warm.append(np.asarray(mcmc.get_extra_fields(group_by_chain=True)["num_steps"]).sum(1))
        mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("num_steps",))
        x = mcmc.get_samples(group_by_chain=True)          # (nb, n, d)
        steps_all.append(np.asarray(mcmc.get_extra_fields(group_by_chain=True)["num_steps"]))
        for c in range(nb):
            p = np.asarray(ps(x[c]))
            if truth is None:
                psum = psum + p.sum(0)
                count += p.shape[0]
                p0_series.append(p[:, 0, 0])
            else:
                b2sq.append(b2sq_chain(p, truth))
        del x
    steps = np.concatenate(steps_all)
    out = {"warm_grads": np.concatenate(warm).mean(),
           "grads_cum": np.cumsum(steps, axis=1).mean(axis=0),
           "mean_steps": steps.mean()}
    if truth is None:
        out["power_mean"] = psum / count
        # rough relative error of the k=0 reference value: sqrt(var * tau / N) / mean
        p0 = np.concatenate(p0_series)
        tau = np.mean([integrated_autocorr_time(s) for s in p0_series])
        out["k0_relerr"] = np.std(p0) * np.sqrt(tau / len(p0)) / np.mean(p0)
        out["k0_tau"] = tau * thinning
    else:
        out["b2sq"] = np.array(b2sq)
    return out


def nuts_ess(Lsize, lam, m2, truth, key, n_chains, n_warmup, n_samples):
    r = run_nuts(Lsize, lam, m2, key, n_chains, n_warmup, n_samples, truth=truth)
    b2 = np.sqrt(r["b2sq"].mean(axis=0))
    ess, n = ess_per_grad_from_curve(b2, r["grads_cum"], r["warm_grads"])
    return ess, n, r, b2


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def cross_check(Lsize, n_chains, n_samples):
    """Step 1: BlackJAX vs NumPy MCLMC on the exactly solvable free field."""
    m2 = 0.5
    d = Lsize**2
    truth = free_field_power_exact(Lsize, m2)
    print(f"\n=== Step 1: cross-check on free field (L = {Lsize}, lam = 0, m2 = {m2}) ===")

    logdensity = lambda x: -make_action(Lsize, 0.0, m2)(x)

    # (a) Tuning: what (eps, L) does each implementation pick, at what cost?
    rng = np.random.default_rng(0)
    s = MCLMC(make_phi4(Lsize, 0.0, m2), x0=rng.standard_normal(d), seed=0,
              target_energy_var=5e-4)
    s.tune(verbose=False)
    print(f"tuning  NumPy   : eps = {s.eps:.3f}, L = {s.nu:.2f}, "
          f"tuning grads = {s.n_grads}")
    bj = run_mclmc_blackjax(logdensity, jnp.asarray(rng.standard_normal(d)),
                            jax.random.PRNGKey(0), n_samples, Lsize, truth)
    print(f"tuning  BlackJAX: eps = {bj['eps']:.3f}, L = {bj['L']:.2f}, "
          f"tuning grads = {bj['tune_grads']}")

    # (b) Dynamics: both samplers at the SAME (eps, L), tuning cost excluded,
    #     same chain-averaged b2 metric. These should agree within noise.
    eps, L = bj["eps"], bj["L"]
    alg = blackjax.mclmc(logdensity, L=L, step_size=eps)

    @jax.jit
    def bj_chain(key):
        k0, k1 = jax.random.split(key)
        st = alg.init(jax.random.normal(k0, (d,)), k1)
        def body(st, k):
            st, _ = alg.step(k, st)
            return st, power_spectrum_jax(st.position, Lsize)
        # short burn-in so both start from equilibrium
        st, _ = jax.lax.scan(body, st, jax.random.split(k0, 500))
        return jax.lax.scan(body, st, jax.random.split(k1, n_samples))[1]

    bj_power = np.stack([np.asarray(bj_chain(k))
                         for k in jax.random.split(jax.random.PRNGKey(3), n_chains)])
    np_power = []
    for c in range(n_chains):
        s = MCLMC(make_phi4(Lsize, 0.0, m2), x0=rng.standard_normal(d), seed=100 + c)
        s.eps, s.nu = eps, L
        for _ in range(500):
            s.step()
        ps = np.empty((n_samples, Lsize, Lsize))
        for i in range(n_samples):
            s.step()
            ps[i] = np.abs(np.fft.fft2(s.x.reshape(Lsize, Lsize))) ** 2 / Lsize**2
        np_power.append(ps)
    np_power = np.stack(np_power)
    grads_cum = 2 * np.arange(1, n_samples + 1)
    for name, p in [("NumPy   ", np_power), ("BlackJAX", bj_power)]:
        _, ess = ess_per_grad_from_curve(b2_curve(p, truth), grads_cum, 0)
        maxdev = np.max(np.abs(p.reshape(-1, Lsize, Lsize).mean(0) / truth - 1))
        print(f"dynamics {name} (eps = {eps:.2f}, L = {L:.2f}): sampling-only "
              f"ESS/grad = {ess:.4f}, max |P/P_true - 1| = {maxdev:.3f}")

    # (c) Full pipeline incl. tuning cost, with and without diagonal preconditioning
    for precond in [False, True]:
        ess, ess_s, runs, b2 = mclmc_blackjax_ess(
            logdensity, Lsize, truth, jax.random.PRNGKey(1), n_chains, n_samples,
            precond=precond)
        print(f"BlackJAX MCLMC (precond={precond!s:5}): "
              f"eps = {np.mean([r['eps'] for r in runs]):.3f}, "
              f"L = {np.mean([r['L'] for r in runs]):.2f}, "
              f"<dE^2>/d = {np.mean([r['energy_var'] for r in runs]):.1e}, "
              f"ESS/grad sampling = {ess_s:.4f}, incl. tuning = {ess:.4f}")

    ess, ess_s, r, b2 = nuts_ess(Lsize, 0.0, m2, truth, jax.random.PRNGKey(2),
                                 n_chains, 500, n_samples // 4)
    print(f"NUTS (500 warmup): mean leapfrog steps = {r['mean_steps']:.1f}, "
          f"warmup grads = {r['warm_grads']:.0f}, "
          f"ESS/grad sampling = {ess_s:.4f}, incl. warmup = {ess:.4f}")


def lambda_scan(Lsize, lams, n_chains, n_samples, n_truth_chains, n_truth_samples,
                n_seeds=1, n_tune=2000, truth_thinning=1):
    """Step 2: MCLMC vs NUTS ESS/grad vs lam at m2 = -4. Columns: sampling-only
    ESS/grad and ESS/grad including MCLMC tuning / NUTS warmup. The NUTS
    reference is computed once per lam and shared by all seeds."""
    m2 = -4.0
    print(f"\n=== Step 2: MCLMC vs NUTS on interacting phi^4 (L = {Lsize}, m2 = {m2}) ===")
    print(f"{'':10} {'-- sampling only --':^27} {'-- incl. tuning/warmup --':^27}")
    print(f"{'lam':>5} {'seed':>4} {'MCLMC':>9} {'NUTS':>9} {'ratio':>7} {'MCLMC':>9} "
          f"{'NUTS':>9} {'ratio':>7} {'NUTS steps':>10} {'eps':>6} {'L':>6}  time")
    rows = []
    for i, lam in enumerate(lams):
        t0 = time.time()
        tr = run_nuts(Lsize, lam, m2, jax.random.PRNGKey(1000 + i),
                      n_truth_chains, 1000, n_truth_samples, thinning=truth_thinning)
        truth = tr["power_mean"]
        print(f"{lam:5.2f}  reference: {n_truth_chains} x {n_truth_samples} NUTS samples, "
              f"tau(k=0) = {tr['k0_tau']:.0f} samples, rel. error of k=0 mode ~ "
              f"{tr['k0_relerr']:.3f}  [{time.time() - t0:.0f}s]", flush=True)

        logdensity = lambda x, lam=lam: -make_action(Lsize, lam, m2)(x)
        for seed in range(n_seeds):
            t1 = time.time()
            m_all, m_s, runs, _ = mclmc_blackjax_ess(
                logdensity, Lsize, truth, jax.random.PRNGKey(10 + i + 1000 * seed),
                n_chains, n_samples, precond=False, n_tune=n_tune)
            n_all, n_s, r, _ = nuts_ess(Lsize, lam, m2, truth,
                                        jax.random.PRNGKey(20 + i + 1000 * seed),
                                        n_chains, 500, n_samples // 4)
            rows.append((lam, seed, m_s, n_s, m_all, n_all))
            print(f"{lam:5.2f} {seed:4d} {m_s:9.4f} {n_s:9.4f} {m_s / n_s:7.1f} "
                  f"{m_all:9.4f} {n_all:9.4f} {m_all / n_all:7.1f} "
                  f"{r['mean_steps']:10.1f} {np.mean([x['eps'] for x in runs]):6.2f} "
                  f"{np.mean([x['L'] for x in runs]):6.2f}  {time.time() - t1:.0f}s",
                  flush=True)
    rows = np.array(rows)
    if n_seeds > 1:
        print("\nsummary over seeds: ratio MCLMC/NUTS, mean +- std")
        for lam in lams:
            sel = rows[rows[:, 0] == lam]
            rs, ra = sel[:, 2] / sel[:, 3], sel[:, 4] / sel[:, 5]
            print(f"{lam:5.2f}  sampling only {np.nanmean(rs):5.1f} +- {np.nanstd(rs):4.1f}   "
                  f"incl. tuning {np.nanmean(ra):5.1f} +- {np.nanstd(ra):4.1f}")
    return rows


def plot(rows, Lsize, fname):
    import matplotlib.pyplot as plt
    """rows: (lam, seed, m_s, n_s, m_all, n_all). Mean over seeds, with
    min-max error bars when there is more than one seed."""
    lams = np.unique(rows[:, 0])

    def agg(col):
        v = [rows[rows[:, 0] == l, col] for l in lams]
        mean = np.array([np.nanmean(x) for x in v])
        err = np.array([[m - np.nanmin(x), np.nanmax(x) - m] for x, m in zip(v, mean)]).T
        return mean, err

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (cm, cn, title) in zip(axes, [(2, 3, "sampling only"),
                                          (4, 5, "incl. tuning / warmup")]):
        (m, me), (n, ne) = agg(cm), agg(cn)
        ax.errorbar(lams, m, yerr=me, fmt="o-", capsize=3, label="MCLMC (BlackJAX)")
        ax.errorbar(lams, n, yerr=ne, fmt="s--", capsize=3, label="NUTS (NumPyro)")
        ax.axvline(4.25, color="gray", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$  ($m^2=-4$, line at $\lambda_c\approx4.25$)")
        ax.set_title(f"L = {Lsize}, {title}")
    axes[0].set_ylabel(r"ESS / gradient  ($b_2 = 0.1$ on $|\tilde\phi_k|^2$)")
    axes[0].legend()
    fig.suptitle(r"Lattice $\phi^4$: MCLMC vs NUTS")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"saved {fname}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=1,
                    help="independent repeats of the MCLMC/NUTS comparison per lam")
    ap.add_argument("--skip-crosscheck", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--lams", default=None,
                    help="comma-separated lambda values, overriding the default scan")
    args = ap.parse_args()

    if args.quick:
        cfg = dict(n_chains=2, n_samples=4000, truth_chains=4, truth_samples=2000,
                   lams=[5.0, 4.0])
    else:
        cfg = dict(n_chains=8, n_samples=20000, truth_chains=16, truth_samples=10000,
                   lams=[6.0, 5.0, 4.5, 4.25, 4.0, 3.5])
    # Bigger lattices decorrelate more slowly (critical slowing down near
    # lam_c): scale chain lengths and tuning with L. The reference is thinned
    # to keep memory flat; its NUTS cost still grows with L.
    if args.lams:
        cfg["lams"] = [float(v) for v in args.lams.split(",")]
    scale = max(args.L // 16, 1)
    t0 = time.time()
    if not args.skip_crosscheck:
        cross_check(args.L, cfg["n_chains"], cfg["n_samples"])
    rows = lambda_scan(args.L, cfg["lams"], cfg["n_chains"], cfg["n_samples"] * scale,
                       cfg["truth_chains"], cfg["truth_samples"] * scale,
                       n_seeds=args.seeds, n_tune=2000 * scale, truth_thinning=scale)
    out = f"benchmark_L{args.L}{args.tag}"
    np.save(f"{out}.npy", rows)
    plot(rows, args.L, f"{out}.png")
    print(f"total time {time.time() - t0:.0f}s")
