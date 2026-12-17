"""
Step 3: a small field-level inference problem with an exact answer.

A stand-in for Bayer, Seljak & Modi (arXiv:2307.09504) without N-body:
the forward model is linear, so the posterior can be computed exactly and
every sampler can be scored against the truth instead of a reference chain.

Model (3D periodic box, n^3 voxels of side `cell` Mpc/h, default 16^3 x 4 Mpc/h,
the smallest grid in the paper):
    theta = (Omega_m, sigma_8)      uniform prior on [0.1, 0.6] x [0.4, 1.2]
    s     ~ N(0, I)                 whitened initial modes, n^3 numbers
    delta = IFFT( sqrt(P_theta(k)) * FFT(s) )      linear density field
    d     = delta + noise,  noise ~ N(0, N) per voxel
P_theta: BBKS transfer function with shape Gamma = Omega_m h, n_s = 0.96,
normalized to sigma_8. This replaces pmwd's LPT/PM forward model; the
parameterization (whitened modes + cosmology) is the same as in the paper.

Exact posterior: given theta, every Fourier mode is an independent Gaussian
(Wiener filter), and p(d | theta) is a Gaussian with diagonal covariance in
Fourier space. Integrating over theta on a 2D grid gives exact moments of
(Omega_m, sigma_8) and of every s_x.

Sampled coordinates: q = (z, u). The mode part is s = C z, where C is either
the identity or the paper's Fourier preconditioner. The paper rescales modes
by (P+N)/N; here that is c_k = sqrt(N / (P_fid(k) + N)), the posterior std
of each mode at the fiducial cosmology. u holds logit-transformed (Omega_m,
sigma_8).

Metric (Robnik et al.): b^2(n) = mean_i (E_n[x_i^2] - E[x_i^2])^2 / Var[x_i^2],
averaged over chains, for the modes s. ESS = 1/b^2, so b^2 = 0.01 means
ESS = 100. We report 100 / (gradients until b^2 < 0.01), with and without
tuning/warmup cost. For (Omega_m, sigma_8) a first crossing of b^2 by just
2 numbers is mostly luck, so there we use the autocorrelation ESS (summed
over chains, worse of the two) divided by the gradients spent.

Usage (in the `mclmc` conda env):
    python field_level_gaussian.py --quick      # smoke test, ~minutes
    python field_level_gaussian.py              # full run
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import blackjax
from blackjax.mcmc.integrators import isokinetic_mclachlan
from numpyro.infer import HMC, MCMC, NUTS

from mclmc import integrated_autocorr_time

H, NS = 0.7, 0.96
PRIOR_LO = np.array([0.1, 0.4])          # Omega_m, sigma_8
PRIOR_HI = np.array([0.6, 1.2])
FID = np.array([0.3, 0.8])
B2_TARGET = 0.01                          # ESS = 1 / b^2 = 100


# ----------------------------------------------------------------------------
# Linear power spectrum (BBKS), normalized to sigma_8, in grid units
# ----------------------------------------------------------------------------
_KQ = jnp.logspace(-4, 2, 4000)           # quadrature grid for sigma(R=8)


def _p_unnorm(k, Om):
    gamma = Om * H
    q = jnp.where(k > 0, k / gamma, 1.0)
    T = (jnp.log(1 + 2.34 * q) / (2.34 * q)
         * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25)
    return jnp.where(k > 0, k**NS * T**2, 0.0)


def _sigma8_unnorm_sq(Om):
    x = _KQ * 8.0
    W = 3 * (jnp.sin(x) - x * jnp.cos(x)) / x**3
    integrand = _KQ**3 * _p_unnorm(_KQ, Om) * W**2 / (2 * jnp.pi**2)
    return jnp.trapezoid(integrand, jnp.log(_KQ))


def power_grid(k, Om, s8, cell):
    """Per-mode variance with orthonormal FFTs: P(k) / V_cell."""
    return s8**2 * _p_unnorm(k, Om) / _sigma8_unnorm_sq(Om) / cell**3


# ----------------------------------------------------------------------------
# Problem: k grids, mock data, preconditioner, log density
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, n=16, cell=4.0, k_noise=0.5, precond=True, seed=0):
        self.n, self.cell, self.d = n, cell, n**3
        self.shape = (n, n, n)
        k1 = 2 * np.pi * np.fft.fftfreq(n, d=cell)
        kh = 2 * np.pi * np.fft.rfftfreq(n, d=cell)
        self.k_full = np.sqrt(sum(a**2 for a in np.meshgrid(k1, k1, k1, indexing="ij")))
        self.k_half = jnp.asarray(np.sqrt(sum(
            a**2 for a in np.meshgrid(k1, k1, kh, indexing="ij"))))

        # noise per voxel = signal power at k_noise (SNR = 1 there)
        self.N = float(power_grid(jnp.asarray(k_noise), *FID, cell))

        rng = np.random.default_rng(seed)
        s_true = rng.standard_normal(self.shape)
        delta = self._field(jnp.asarray(s_true), *FID)
        self.data = np.asarray(delta) + np.sqrt(self.N) * rng.standard_normal(self.shape)

        S_fid = power_grid(self.k_half, *FID, cell)
        self.c = jnp.sqrt(self.N / (S_fid + self.N)) if precond else jnp.ones_like(S_fid)
        self.precond = precond

    def _field(self, s, Om, s8):
        S = power_grid(self.k_half, Om, s8, self.cell)
        # P(k=0) = 0 and d sqrt(S)/dS is infinite there: 0 * inf = NaN in the
        # theta gradient. Take the sqrt only where S > 0.
        sqrtS = jnp.where(S > 0, jnp.sqrt(jnp.where(S > 0, S, 1.0)), 0.0)
        return jnp.fft.irfftn(sqrtS * jnp.fft.rfftn(s, norm="ortho"),
                              s=self.shape, norm="ortho")

    def unpack(self, q):
        """q -> (s in real space, (Omega_m, sigma_8), log|Jacobian| of logit)."""
        z = q[:-2].reshape(self.shape)
        s = jnp.fft.irfftn(self.c * jnp.fft.rfftn(z, norm="ortho"), s=self.shape,
                           norm="ortho")
        sig = jax.nn.sigmoid(q[-2:])
        theta = PRIOR_LO + (PRIOR_HI - PRIOR_LO) * sig
        logjac = jnp.sum(jnp.log(PRIOR_HI - PRIOR_LO) + jnp.log(sig) + jnp.log1p(-sig))
        return s, theta, logjac

    def logdensity(self, q):
        s, (Om, s8), logjac = self.unpack(q)
        delta = self._field(s, Om, s8)
        return (-0.5 * jnp.sum(s**2) - 0.5 * jnp.sum((self.data - delta) ** 2) / self.N
                + logjac)

    def observables(self, q):
        """x = (s_1..s_d, Omega_m, sigma_8), whose second moments are scored."""
        s, theta, _ = self.unpack(q)
        return jnp.concatenate([s.ravel(), theta])

    def initial_position(self, key):
        return jnp.concatenate([jax.random.normal(key, (self.d,)), jnp.zeros(2)])


# ----------------------------------------------------------------------------
# Exact posterior moments by quadrature over (Omega_m, sigma_8)
# ----------------------------------------------------------------------------
def _loglike_grid(prob, D2, Oms, s8s):
    """log p(d | theta) on a grid; D2 = |FFT(d)|^2 (ortho), full k grid."""
    k = jnp.asarray(prob.k_full)
    out = np.empty((len(Oms), len(s8s)))
    for i, Om in enumerate(Oms):
        shape = np.asarray(power_grid(k, Om, 1.0, prob.cell))
        S = s8s[:, None, None, None] ** 2 * shape[None]
        lam = S + prob.N
        out[i] = -0.5 * np.sum(D2[None] / lam + np.log(lam), axis=(1, 2, 3))
    return out


def exact_moments(prob, n_grid=120):
    """Returns E[x^2], Var[x^2] for x = (s, Omega_m, sigma_8), plus the
    posterior mean/std of theta. Coarse grid over the prior first, then a
    fine grid over the region holding the posterior mass."""
    D = np.fft.fftn(prob.data, norm="ortho")
    D2 = np.abs(D) ** 2

    Oms = np.linspace(PRIOR_LO[0], PRIOR_HI[0], 60)
    s8s = np.linspace(PRIOR_LO[1], PRIOR_HI[1], 60)
    ll = _loglike_grid(prob, D2, Oms, s8s)
    w = np.exp(ll - ll.max())
    keep_i, keep_j = np.nonzero(w > 1e-10)
    pad = lambda g, lo, hi: (max(g[0], g[max(lo - 1, 0)]), min(g[-1], g[min(hi + 1, len(g) - 1)]))
    om_lo, om_hi = pad(Oms, keep_i.min(), keep_i.max())
    s8_lo, s8_hi = pad(s8s, keep_j.min(), keep_j.max())

    Oms = np.linspace(om_lo, om_hi, n_grid)
    s8s = np.linspace(s8_lo, s8_hi, n_grid)
    ll = _loglike_grid(prob, D2, Oms, s8s)
    w = np.exp(ll - ll.max())
    w /= w.sum()                           # uniform prior, uniform grid

    # theta moments
    OM, S8 = np.meshgrid(Oms, s8s, indexing="ij")
    th_m2, th_m4, th_mean, th_m2c = [], [], [], []
    for T in (OM, S8):
        th_mean.append(np.sum(w * T))
        th_m2.append(np.sum(w * T**2))
        th_m4.append(np.sum(w * T**4))

    # mode moments: given theta, s_k | d ~ N(sqrt(S) D / (S+N), N / (S+N))
    k = jnp.asarray(prob.k_full)
    E2 = np.zeros(prob.shape)
    E4 = np.zeros(prob.shape)
    for i, Om in enumerate(Oms):
        shape = np.asarray(power_grid(k, Om, 1.0, prob.cell))
        for j, s8 in enumerate(s8s):
            if w[i, j] < 1e-14:
                continue
            S = s8**2 * shape
            mu = np.fft.ifftn(np.sqrt(S) * D / (S + prob.N), norm="ortho").real
            v = np.mean(prob.N / (S + prob.N))
            E2 += w[i, j] * (mu**2 + v)
            E4 += w[i, j] * (mu**4 + 6 * mu**2 * v + 3 * v**2)
    E2 = np.concatenate([E2.ravel(), th_m2])
    E4 = np.concatenate([E4.ravel(), th_m4])
    th_mean = np.array(th_mean)
    th_std = np.sqrt(np.array(th_m2) - th_mean**2)
    edge = (OM.min(), OM.max(), S8.min(), S8.max())
    return E2, E4 - E2**2, th_mean, th_std, edge


# ----------------------------------------------------------------------------
# Metric
# ----------------------------------------------------------------------------
def b2_curves(x2_running, E2, V2, d):
    """x2_running: (..., n, d+2) running means of x^2. Returns (modes, theta)."""
    r = (x2_running - E2) ** 2 / V2
    return r[..., :d].mean(-1), r[..., d:].mean(-1)


def ess_per_grad(b2, grads_cum, warm_grads):
    hit = np.nonzero(b2 < B2_TARGET)[0]
    hit = hit[hit > 10]
    if hit.size == 0:
        return np.nan, np.nan
    i = hit[0]
    ess = 1 / B2_TARGET
    return ess / (warm_grads + grads_cum[i]), ess / grads_cum[i]


# ----------------------------------------------------------------------------
# Samplers
# ----------------------------------------------------------------------------
def run_mclmc(prob, E2, V2, key, n_samples, n_tune=5000, desired_energy_var=5e-4,
              diag_precond=False, eps_scale=1.0, energy_check=False, n_check=500,
              record=None, check_threshold=None, monitor_block=None):
    """Unadjusted MCLMC. With E2 = None (no exact answer, e.g. the pmwd problem)
    the b^2 tracking is skipped and record(position) is stored at every step."""
    init_key, tune_key, run_key, x_key = jax.random.split(key, 4)
    state = blackjax.mcmc.mclmc.init(prob.initial_position(x_key), prob.logdensity,
                                     init_key)
    kernel = blackjax.mcmc.mclmc.build_kernel(integrator=isokinetic_mclachlan)
    state, params, n_tune_steps = blackjax.mclmc_find_L_and_step_size(
        mclmc_kernel=kernel, num_steps=n_tune, state=state, rng_key=tune_key,
        logdensity_fn=prob.logdensity, desired_energy_var=desired_energy_var,
        diagonal_preconditioning=diag_precond)
    # eps_scale < 1 backs the step size off from the tuned value, away from the
    # integrator's stability edge (the tuner tends to settle right at it).
    params = params._replace(step_size=params.step_size * eps_scale)
    n_check_steps = 0
    if energy_check:
        # Safeguard: the tuner can settle at the integrator's stability edge,
        # where rare huge energy errors bias the result. Run a short probe at
        # the tuned step size and shrink it by 0.8x until the measured energy
        # error per dimension is below the tuner's own target (or below
        # check_threshold, if given).
        @jax.jit
        def probe(state, key, step_size):
            def body(st, k):
                st, info = kernel(k, st, prob.logdensity, params.inverse_mass_matrix,
                                  params.L, step_size)
                return st, info.energy_change
            st, dE = jax.lax.scan(body, state, jax.random.split(key, n_check))
            return st, jnp.mean(dE ** 2) / (prob.d + 2)
        check_key, run_key = jax.random.split(run_key)
        for i in range(10):
            state, ev = probe(state, jax.random.fold_in(check_key, i), params.step_size)
            n_check_steps += n_check
            if float(ev) <= (check_threshold or desired_energy_var):
                break
            params = params._replace(step_size=params.step_size * 0.8)
    alg = blackjax.mclmc(prob.logdensity, L=params.L, step_size=params.step_size,
                         inverse_mass_matrix=params.inverse_mass_matrix)
    if E2 is None and monitor_block:
        # Block-by-block energy check during sampling: the energy error can come
        # from rare large jumps that a short probe misses. If a block's energy
        # error per dimension exceeds the threshold, shrink the step size by
        # 0.8x and count everything sampled so far as warmup.
        thr = check_threshold or desired_energy_var

        @jax.jit
        def block(st, key, step_size):
            def body(st, k):
                st, info = kernel(k, st, prob.logdensity, params.inverse_mass_matrix,
                                  params.L, step_size)
                return st, (info.energy_change, record(st.position))
            return jax.lax.scan(body, st, jax.random.split(key, monitor_block))

        recs, dEs, discarded, shrinks, b = [], [], 0, 0, 0
        max_blocks = 3 * n_samples // monitor_block
        while len(recs) * monitor_block < n_samples and b < max_blocks:
            state, (dE, rec) = block(state, jax.random.fold_in(run_key, b), params.step_size)
            b += 1
            dE = np.asarray(dE)
            if np.mean(dE**2) / (prob.d + 2) > thr and shrinks < 10:
                discarded += (len(recs) + 1) * monitor_block
                recs, dEs = [], []
                params = params._replace(step_size=params.step_size * 0.8)
                shrinks += 1
                continue
            recs.append(np.asarray(rec))
            dEs.append(dE)
        rec, dE = np.concatenate(recs), np.concatenate(dEs)
        return dict(rec=rec, grads_cum=2 * np.arange(1, len(rec) + 1),
                    warm_grads=2 * (n_tune_steps + n_check_steps + discarded),
                    eps=float(params.step_size), L=float(params.L),
                    energy_var=float(np.mean(dE**2) / (prob.d + 2)),
                    shrinks=shrinks, discarded=discarded)
    if E2 is None:
        @jax.jit
        def sample_rec(state, key):
            def body(st, k):
                st, info = alg.step(k, st)
                return st, (info.energy_change, record(st.position))
            return jax.lax.scan(body, state, jax.random.split(key, n_samples))[1]
        dE, rec = map(np.asarray, sample_rec(state, run_key))
        return dict(rec=rec, grads_cum=2 * np.arange(1, n_samples + 1),
                    warm_grads=2 * (n_tune_steps + n_check_steps),
                    eps=float(params.step_size), L=float(params.L),
                    energy_var=float(np.mean(dE**2) / (prob.d + 2)))
    E2j, V2j = jnp.asarray(E2), jnp.asarray(V2)

    @jax.jit
    def sample(state, key):
        def body(carry, k):
            st, acc, i = carry
            st, info = alg.step(k, st)
            acc = acc + prob.observables(st.position) ** 2
            r = (acc / i - E2j) ** 2 / V2j
            return (st, acc, i + 1), (r[:prob.d].mean(), r[prob.d:].mean(),
                                      info.energy_change, st.position[-2:])
        init = (state, jnp.zeros(prob.d + 2), 1.0)
        return jax.lax.scan(body, init, jax.random.split(key, n_samples))[1]

    b2m, b2t, dE, u = map(np.asarray, sample(state, run_key))
    theta = PRIOR_LO + (PRIOR_HI - PRIOR_LO) / (1 + np.exp(-u))
    return dict(b2_modes=b2m, b2_theta=b2t, theta=theta,
                grads_cum=2 * np.arange(1, n_samples + 1),
                warm_grads=2 * (n_tune_steps + n_check_steps),
                eps=float(params.step_size), L=float(params.L),
                energy_var=float(np.mean(dE**2) / (prob.d + 2)))


def run_adjusted_mclmc(prob, E2, V2, key, n_samples, n_tune=5000, target_accept=0.9,
                       n_steps=2.0, record=None):
    """Adjusted MCLMC (Robnik et al., "MAMS"): MCLMC trajectories with a
    Metropolis accept/reject step, so integration errors cannot bias the
    result. Number of integration steps per proposal is random with mean
    L / eps (BlackJAX recipe); the tuner targets an acceptance rate."""
    from blackjax.mcmc.adjusted_mclmc import rescale
    from blackjax.mcmc import adjusted_mclmc_dynamic as amd

    n_steps_fn = lambda k, avg: jnp.round(jax.random.uniform(k) * rescale(avg) + 0.5).astype(int)
    kernel = amd.build_kernel(integrator=isokinetic_mclachlan,
                              integration_steps_fn=n_steps_fn)
    init_key, tune_key, run_key, x_key = jax.random.split(key, 4)
    state = amd.init(prob.initial_position(x_key), prob.logdensity, init_key)
    state, params, n_tune_int = blackjax.adjusted_mclmc_find_L_and_step_size(
        mclmc_kernel=kernel, logdensity_fn=prob.logdensity, num_steps=n_tune,
        state=state, rng_key=tune_key, target=target_accept,
        diagonal_preconditioning=False, target_num_integration_steps=float(n_steps))
    avg = params.L / params.step_size
    if E2 is None:      # no exact answer: store record(position) instead of b^2
        @jax.jit
        def sample_rec(state, key):
            def body(st, k):
                st, info = kernel(rng_key=k, state=st, logdensity_fn=prob.logdensity,
                                  step_size=params.step_size,
                                  inverse_mass_matrix=params.inverse_mass_matrix,
                                  integration_steps_params=(avg,))
                return st, (info.acceptance_rate, info.num_integration_steps,
                            record(st.position))
            return jax.lax.scan(body, state, jax.random.split(key, n_samples))[1]
        acc, nint, rec = map(np.asarray, sample_rec(state, run_key))
        return dict(rec=rec, grads_cum=2 * np.cumsum(nint), warm_grads=2 * int(n_tune_int),
                    eps=float(params.step_size), L=float(params.L),
                    accept=float(acc.mean()), mean_steps=float(nint.mean()))
    E2j, V2j = jnp.asarray(E2), jnp.asarray(V2)

    @jax.jit
    def sample(state, key):
        def body(carry, k):
            st, acc, i = carry
            st, info = kernel(rng_key=k, state=st, logdensity_fn=prob.logdensity,
                              step_size=params.step_size,
                              inverse_mass_matrix=params.inverse_mass_matrix,
                              integration_steps_params=(avg,))
            acc = acc + prob.observables(st.position) ** 2
            r = (acc / i - E2j) ** 2 / V2j
            return (st, acc, i + 1), (r[:prob.d].mean(), r[prob.d:].mean(),
                                      info.acceptance_rate, info.num_integration_steps,
                                      st.position[-2:])
        init = (state, jnp.zeros(prob.d + 2), 1.0)
        return jax.lax.scan(body, init, jax.random.split(key, n_samples))[1]

    b2m, b2t, acc, nint, u = map(np.asarray, sample(state, run_key))
    theta = PRIOR_LO + (PRIOR_HI - PRIOR_LO) / (1 + np.exp(-u))
    # McLachlan integrator: 2 gradients per integration step
    return dict(b2_modes=b2m, b2_theta=b2t, theta=theta,
                grads_cum=2 * np.cumsum(nint), warm_grads=2 * int(n_tune_int),
                eps=float(params.step_size), L=float(params.L),
                accept=float(acc.mean()), mean_steps=float(nint.mean()))


def run_hmc_like(prob, E2, V2, key, n_samples, kind="nuts", n_warmup=500):
    pot = lambda q: -prob.logdensity(q)
    kernel = (NUTS(potential_fn=pot) if kind == "nuts" else
              HMC(potential_fn=pot, num_steps=40, target_accept_prob=0.65))
    mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_samples, progress_bar=False)
    k_init, k_run = jax.random.split(key)
    mcmc.warmup(k_run, init_params=prob.initial_position(k_init), collect_warmup=True,
                extra_fields=("num_steps",))
    warm = int(np.sum(mcmc.get_extra_fields()["num_steps"]))
    mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("num_steps",))
    q = mcmc.get_samples()
    steps = np.asarray(mcmc.get_extra_fields()["num_steps"])
    obs = jax.jit(jax.vmap(prob.observables))
    x2 = np.concatenate([np.asarray(obs(q[i:i + 500])) ** 2
                         for i in range(0, n_samples, 500)])
    running = np.cumsum(x2, axis=0) / np.arange(1, n_samples + 1)[:, None]
    b2m, b2t = b2_curves(running, E2, V2, prob.d)
    theta = PRIOR_LO + (PRIOR_HI - PRIOR_LO) / (1 + np.exp(-np.asarray(q[:, -2:])))
    return dict(b2_modes=b2m, b2_theta=b2t, theta=theta, grads_cum=np.cumsum(steps),
                warm_grads=warm, mean_steps=steps.mean())


def evaluate(name, runs):
    """Modes: b^2 averaged over chains, first crossing of b^2 = 0.01.
    Theta: with only 2 parameters the first crossing of b^2 is mostly luck,
    so use the autocorrelation ESS (Sokal windowing) of Omega_m and sigma_8,
    summed over chains, taking the worse of the two."""
    g = np.mean([r["grads_cum"] for r in runs], axis=0)
    w = np.mean([r["warm_grads"] for r in runs])
    out = {}
    b2 = np.mean([r["b2_modes"] for r in runs], axis=0)
    out["modes"] = ess_per_grad(b2, g, w)
    out["b2_final_modes"] = b2[-1]
    out["b2_final_theta"] = np.mean([r["b2_theta"] for r in runs], axis=0)[-1]

    ess = np.zeros(2)
    for r in runs:
        n = len(r["theta"])
        ess += [n / integrated_autocorr_time(r["theta"][:, j]) for j in range(2)]
    ess_min = ess.min()
    grads_s = sum(r["grads_cum"][-1] for r in runs)
    grads_all = grads_s + sum(r["warm_grads"] for r in runs)
    out["theta"] = (ess_min / grads_all, ess_min / grads_s)
    out["theta_ess"] = ess
    th = np.concatenate([r["theta"] for r in runs])
    out["theta_mean"], out["theta_std"] = th.mean(0), th.std(0)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--chains", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--samplers", default="mclmc,nuts,hmc")
    ap.add_argument("--precond", choices=["none", "fourier", "both"], default="both")
    ap.add_argument("--amclmc-steps", default="2",
                    help="comma list of mean integration steps per proposal for amclmc; "
                         "samples and tuning proposals scale as 2/steps so every variant "
                         "gets the same gradient budget")
    ap.add_argument("--mclmc-eps-scale", type=float, default=1.0,
                    help="multiply the tuned MCLMC step size by this factor")
    ap.add_argument("--energy-check", action="store_true",
                    help="after tuning, shrink MCLMC's step size until a short probe's "
                         "energy error is below the tuning target")
    args = ap.parse_args()
    n_chains = args.chains or (2 if args.quick else 4)
    n_samples = args.samples or (2000 if args.quick else 10000)
    samplers = []
    for name in args.samplers.split(","):
        if name == "amclmc":
            samplers += [f"amclmc{s}" for s in args.amclmc_steps.split(",")]
        else:
            samplers.append(name)
    preconds = {"none": [False], "fourier": [True], "both": [False, True]}[args.precond]

    t0 = time.time()
    rows = []
    E2 = None
    for precond in preconds:
        prob = Problem(n=args.n, precond=precond)
        if E2 is None:      # data and exact posterior do not depend on precond
            E2, V2, th_mean, th_std, edge = exact_moments(prob)
            print(f"grid {args.n}^3 x {prob.cell} Mpc/h, d = {prob.d + 2}, "
                  f"noise var/voxel = {prob.N:.3g}")
            print(f"exact posterior: Omega_m = {th_mean[0]:.4f} +- {th_std[0]:.4f}, "
                  f"sigma_8 = {th_mean[1]:.4f} +- {th_std[1]:.4f}  "
                  f"(truth {FID[0]}, {FID[1]}; fine grid Om [{edge[0]:.3f}, {edge[1]:.3f}], "
                  f"s8 [{edge[2]:.3f}, {edge[3]:.3f}])  [{time.time() - t0:.0f}s]",
                  flush=True)
        print(f"\n--- mode preconditioning: {'Fourier (P+N)/N' if precond else 'none'} ---")
        print(f"{'sampler':8} {'ESS/grad modes':>22} {'ESS/grad theta':>22} "
              f"{'b2 end m/t':>16} {'Om mean+-std':>16} {'s8 mean+-std':>16}  info")
        print(f"{'':8} {'b2 crossing':>22} {'autocorr, worse of 2':>22}")
        print(f"{'':8} {'(sampling | +tuning)':>22} {'(sampling | +tuning)':>22}")
        keys = jax.random.split(jax.random.PRNGKey(42), n_chains)
        for name in samplers:
            t1 = time.time()
            if name == "mclmc":
                runs = [run_mclmc(prob, E2, V2, k, n_samples, eps_scale=args.mclmc_eps_scale,
                                  energy_check=args.energy_check)
                        for k in keys]
                info = (f"eps = {np.mean([r['eps'] for r in runs]):.3f}, "
                        f"L = {np.mean([r['L'] for r in runs]):.2f}, "
                        f"<dE^2>/d = {np.mean([r['energy_var'] for r in runs]):.1e}")
            elif name.startswith("amclmc"):
                st = float(name[len("amclmc"):])
                runs = [run_adjusted_mclmc(prob, E2, V2, k, max(int(n_samples * 2 / st), 1000),
                                           n_tune=max(int(5000 * 2 / st), 1000), n_steps=st)
                        for k in keys]
                info = (f"eps = {np.mean([r['eps'] for r in runs]):.3f}, "
                        f"L = {np.mean([r['L'] for r in runs]):.2f}, "
                        f"accept = {np.mean([r['accept'] for r in runs]):.2f}, "
                        f"steps/proposal = {np.mean([r['mean_steps'] for r in runs]):.1f}")
            else:
                ns = max(n_samples // 5, 500)       # each NUTS/HMC sample costs ~10-100 grads
                runs = [run_hmc_like(prob, E2, V2, k, ns, kind=name) for k in keys]
                info = f"mean grads/sample = {np.mean([r['mean_steps'] for r in runs]):.1f}"
            ev = evaluate(name, runs)
            (m_all, m_s), (t_all, t_s) = ev["modes"], ev["theta"]
            print(f"{name:8} {m_s:10.2e} | {m_all:9.2e} {t_s:10.2e} | {t_all:9.2e} "
                  f"{ev['b2_final_modes']:7.1e}/{ev['b2_final_theta']:7.1e} "
                  f"{ev['theta_mean'][0]:.3f}+-{ev['theta_std'][0]:.3f} "
                  f"{ev['theta_mean'][1]:.3f}+-{ev['theta_std'][1]:.3f}   "
                  f"{info}, ESS(Om, s8) = {ev['theta_ess'].round(0)}  "
                  f"[{time.time() - t1:.0f}s]", flush=True)
            rows.append((precond, name, m_s, m_all, t_s, t_all))
    print(f"\ntotal time {time.time() - t0:.0f}s")
