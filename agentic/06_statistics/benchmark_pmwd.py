"""
MCLMC vs adjusted MCLMC vs NUTS on the pmwd field-level problem
(field_level_pmwd.py), where no exact posterior exists.

Scoring without an exact answer
-------------------------------
Recorded at every step: (Omega_m, sigma_8) and the power of the whitened
initial field s in 6 k bins, P_s(k_bin) = mean |FFT_ortho(s)|^2 over the bin.
The first 10% of each chain is discarded.

Efficiency: autocorrelation ESS (Sokal windowing), summed over chains, divided
by the gradients spent; with and without tuning/warmup. For theta the worse of
the two parameters; for the field, the worst and the median of the 6 bins.

Bias: NUTS and adjusted MCLMC are unbiased by construction (Metropolis
accept/reject), unadjusted MCLMC is not. Every sampler's posterior means are
compared to NUTS's as z = (m - m_NUTS) / sqrt(se^2 + se_NUTS^2), with
se = sd / sqrt(ESS). Per-chain means are listed too, since a single stray chain
was how the bias showed up on the Gaussian problem.

Usage (in the `mclmc` conda env):
    python benchmark_pmwd.py --quick                 # smoke test
    python benchmark_pmwd.py                         # 2LPT, 16^3, 4 chains
    python benchmark_pmwd.py --model nbody --steps 10
    # rerun only MCLMC, scored against saved NUTS / adjusted-MCLMC records:
    python benchmark_pmwd.py --samplers mclmc --check-threshold 1e-4 \
        --compare-to benchmark_pmwd_lpt16.npz --tag _tight
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from numpyro.infer import MCMC, NUTS

from field_level_gaussian import run_adjusted_mclmc, run_mclmc
from field_level_pmwd import FID, PmwdProblem
from mclmc import integrated_autocorr_time

K_EDGES = np.array([0.09, 0.2, 0.35, 0.5, 0.7, 0.9, 1.4])     # h/Mpc
BURN = 0.1


def make_record(prob):
    n, cell = prob.n, prob.cell
    k1 = 2 * np.pi * np.fft.fftfreq(n, d=cell)
    kh = 2 * np.pi * np.fft.rfftfreq(n, d=cell)
    k = np.sqrt(sum(a**2 for a in np.meshgrid(k1, k1, kh, indexing="ij")))
    idx = np.digitize(k, K_EDGES) - 1             # -1 or 6 = outside the bins
    masks = jnp.asarray(np.stack([idx == b for b in range(len(K_EDGES) - 1)]), float)
    counts = masks.sum(axis=(1, 2, 3))

    def record(q):
        s, theta, _ = prob.unpack(q)
        p = jnp.abs(jnp.fft.rfftn(s, norm="ortho")) ** 2
        return jnp.concatenate([theta, jnp.tensordot(masks, p, axes=3) / counts])
    return record, np.asarray(counts)


def run_nuts(prob, record, key, n_samples, n_warmup=500):
    pot = lambda q: -prob.logdensity(q)
    mcmc = MCMC(NUTS(potential_fn=pot), num_warmup=n_warmup, num_samples=n_samples,
                progress_bar=False)
    k_init, k_run = jax.random.split(key)
    mcmc.warmup(k_run, init_params=prob.initial_position(k_init), collect_warmup=True,
                extra_fields=("num_steps",))
    warm = int(np.sum(mcmc.get_extra_fields()["num_steps"]))
    mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("num_steps",))
    q = mcmc.get_samples()
    steps = np.asarray(mcmc.get_extra_fields()["num_steps"])
    rec_b = jax.jit(jax.vmap(record))
    rec = np.concatenate([np.asarray(rec_b(q[i:i + 500])) for i in range(0, n_samples, 500)])
    return dict(rec=rec, grads_cum=np.cumsum(steps), warm_grads=warm,
                mean_steps=float(steps.mean()))


def summarize(runs):
    """Pool chains after burn-in: means, sds, ESS per observable, gradients."""
    kept = [r["rec"][int(BURN * len(r["rec"])):] for r in runs]
    n_obs = kept[0].shape[1]
    ess = np.zeros(n_obs)
    for x in kept:
        ess += [len(x) / integrated_autocorr_time(x[:, j]) for j in range(n_obs)]
    pooled = np.concatenate(kept)
    grads_s = sum(r["grads_cum"][-1] for r in runs)
    grads_all = grads_s + sum(r["warm_grads"] for r in runs)
    mean, sd = pooled.mean(0), pooled.std(0)
    return dict(ess=ess, mean=mean, sd=sd, se=sd / np.sqrt(ess),
                chain_means=np.array([x.mean(0) for x in kept]),
                grads_s=grads_s, grads_all=grads_all)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--model", choices=["lpt", "nbody"], default="lpt")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--chains", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--amclmc-steps", type=float, default=16)
    ap.add_argument("--samplers", default="mclmc,amclmc,nuts")
    ap.add_argument("--tag", default="")
    ap.add_argument("--check-threshold", type=float, default=None,
                    help="energy error per dim the MCLMC step size must pass after "
                         "tuning (default: the tuning target, 5e-4)")
    ap.add_argument("--monitor-block", type=int, default=None,
                    help="check MCLMC's energy error every this many steps during "
                         "sampling; shrink the step size and restart if it is too large")
    ap.add_argument("--compare-to", default=None,
                    help="saved .npz from an earlier run: its samplers that are not "
                         "rerun here are loaded and included in the tables")
    args = ap.parse_args()
    n_chains = args.chains or (2 if args.quick else 4)
    n_samples = args.samples or (1000 if args.quick else 10000)

    t0 = time.time()
    prob = PmwdProblem(n=args.n, model=args.model, steps=args.steps)
    record, counts = make_record(prob)
    desc = args.model + (f" + {args.steps} PM steps" if args.model == "nbody" else "")
    print(f"pmwd {args.n}^3 x {prob.cell} Mpc/h, {desc}, d = {prob.d + 2}, "
          f"noise std/voxel {np.sqrt(prob.N):.3f}, Fourier preconditioning; "
          f"truth Omega_m = {FID[0]}, sigma_8 = {FID[1]}; {n_chains} chains")
    print(f"power bins k [h/Mpc]: {K_EDGES}, rfft modes per bin {counts.astype(int)}; "
          f"burn-in {BURN:.0%}  [{time.time() - t0:.0f}s setup]", flush=True)

    keys = jax.random.split(jax.random.PRNGKey(7), n_chains)
    st = args.amclmc_steps
    results = {}
    for name in args.samplers.split(","):
        t1 = time.time()
        runs = []
        for c, k in enumerate(keys):
            if name == "mclmc":
                r = run_mclmc(prob, None, None, k, n_samples, energy_check=True, record=record,
                              check_threshold=args.check_threshold,
                              monitor_block=args.monitor_block)
                info = f"eps {r['eps']:.2f}, L {r['L']:.1f}, <dE^2>/d {r['energy_var']:.1e}"
                if "shrinks" in r:
                    info += f", shrinks during sampling {r['shrinks']} ({r['discarded']} steps discarded)"
            elif name == "amclmc":
                r = run_adjusted_mclmc(prob, None, None, k, max(int(n_samples * 2 / st), 500),
                                       n_tune=max(int(5000 * 2 / st), 500), n_steps=st,
                                       record=record)
                info = (f"eps {r['eps']:.2f}, L {r['L']:.1f}, accept {r['accept']:.2f}, "
                        f"steps/proposal {r['mean_steps']:.1f}")
            elif name == "nuts":
                r = run_nuts(prob, record, k, max(n_samples // 5, 500))
                info = f"grads/sample {r['mean_steps']:.1f}"
            runs.append(r)
            th = r["rec"][int(BURN * len(r["rec"])):, :2].mean(0)
            print(f"  {name} chain {c}: {info}; Om {th[0]:.3f}, s8 {th[1]:.3f}; "
                  f"grads {r['grads_cum'][-1]} + tuning {r['warm_grads']}  "
                  f"[{time.time() - t1:.0f}s]", flush=True)
        results[name] = (summarize(runs), runs)

    if args.compare_to:
        saved = np.load(args.compare_to)
        names = sorted({k.split("_chain")[0] for k in saved.files})
        for name in names:
            if name in results:
                continue
            runs = []
            for c in range(100):
                key = f"{name}_chain{c}"
                if key not in saved.files:
                    break
                g = (saved[key + "_grads"] if key + "_grads" in saved.files
                     else np.array([np.nan, np.nan]))
                runs.append(dict(rec=saved[key], grads_cum=np.array([g[0]]), warm_grads=g[1]))
            results[name] = (summarize(runs), runs)
            print(f"  loaded {name}: {len(runs)} chains from {args.compare_to}"
                  + ("" if np.isfinite(runs[0]["warm_grads"]) else
                     " (no gradient counts saved: efficiency shown as nan)"))

    # ---------------- tables ----------------
    print(f"\n{'sampler':8} {'ESS/grad theta':>22} {'ESS/grad P_s(k) worst':>23} "
          f"{'ESS/grad P_s(k) median':>23}  ESS(Om, s8)")
    print(f"{'':8} {'(sampling | +tuning)':>22} {'(sampling | +tuning)':>23} "
          f"{'(sampling | +tuning)':>23}")
    for name, (S, _) in results.items():
        e_th, e_pk = S["ess"][:2].min(), S["ess"][2:]
        cols = [(e / S["grads_s"], e / S["grads_all"])
                for e in (e_th, e_pk.min(), np.median(e_pk))]
        print(f"{name:8} " + " ".join(f"{a:10.2e} | {b:9.2e}  " for a, b in cols)
              + f" [{S['ess'][0]:.0f}, {S['ess'][1]:.0f}]")

    print(f"\n{'sampler':8} {'Omega_m':>22} {'sigma_8':>22}   per-chain means (Om; s8)")
    for name, (S, _) in results.items():
        cm = S["chain_means"]
        print(f"{name:8} " + " ".join(f"{S['mean'][j]:.4f} +- {S['sd'][j]:.4f}  " for j in (0, 1))
              + "  " + ", ".join(f"{x:.3f}" for x in cm[:, 0]) + "; "
              + ", ".join(f"{x:.3f}" for x in cm[:, 1]))

    if "nuts" in results:
        R = results["nuts"][0]
        print("\nbias check against NUTS: z = (mean - mean_NUTS) / combined MC error; "
              "sd ratio = sd / sd_NUTS")
        for name, (S, _) in results.items():
            if name == "nuts":
                continue
            z = (S["mean"] - R["mean"]) / np.sqrt(S["se"] ** 2 + R["se"] ** 2)
            ratio = S["sd"] / R["sd"]
            print(f"{name:8} theta z = ({z[0]:+.2f}, {z[1]:+.2f}), sd ratio ({ratio[0]:.2f}, "
                  f"{ratio[1]:.2f});  P_s(k) bins: max |z| = {np.abs(z[2:]).max():.2f}, "
                  f"sd ratio {ratio[2:].min():.2f}-{ratio[2:].max():.2f}")

    out = f"benchmark_pmwd_{args.model}{args.n}{args.tag}.npz"
    arrays = {}
    for name, (_, runs) in results.items():
        for c, r in enumerate(runs):
            arrays[f"{name}_chain{c}"] = r["rec"]
            arrays[f"{name}_chain{c}_grads"] = np.array([r["grads_cum"][-1], r["warm_grads"]])
    np.savez(out, **arrays)
    print(f"\nsaved per-step records to {out}; total time {time.time() - t0:.0f}s")
