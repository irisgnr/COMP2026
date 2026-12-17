"""
Step 4: field-level inference with a differentiable particle-mesh forward model
(pmwd), following Bayer, Seljak & Modi (arXiv:2307.09504).

Same parameterization, priors and preconditioning as field_level_gaussian.py,
so the samplers there run unchanged on this problem:

    theta = (Omega_m, sigma_8)      uniform prior on [0.1, 0.6] x [0.4, 1.2]
    s     ~ N(0, I)                 whitened initial modes, n^3 numbers
    delta = pmwd(s, theta)          final (a = 1) matter overdensity on the grid
    d     = delta + noise,  noise ~ N(0, N) per voxel

Forward models (--model):
    lpt    2LPT displacement straight to a = 1, particles scattered (CIC) to the
           n^3 grid. Cheapest; mildly nonlinear.
    nbody  2LPT to a_start = 1/16, then particle-mesh N-body steps to a = 1
           (--steps of them, uniform in a). Closer to the paper.
Other cosmological parameters fixed: Omega_b = 0.05, h = 0.7, n_s = 0.96.
sigma_8 enters through A_s: pmwd's tables are computed at A_s = 1e-9, then
A_s is rescaled so the linear sigma_8 equals the sampled one.

Speed: differentiating pmwd's Boltzmann/growth solver costs ~30 ms per
gradient at 16^3, 3x the particle work. Since sigma_8 is handled through A_s,
the tables depend only on Omega_m, so by default they are precomputed on a
grid of Omega_m values and interpolated (Catmull-Rom, continuous gradient).
--exact-cosmo turns this off. Particles run in float32 by default (pmwd's own
default); the log density is accumulated in float64. Mock data are generated
with the same forward model the samplers use, so there is no model mismatch.

Noise: per-voxel variance N = linear P(k_noise = 0.5 h/Mpc) / V_cell, the same
signal-to-noise convention as the Gaussian problem. Preconditioner: the
Gaussian problem's c_k = sqrt(N / (P_fid(k) + N)) with linear P at a = 1. For
this nonlinear model it is only approximate.

There is no exact posterior here. Unbiasedness has to be checked by comparing
samplers that are unbiased by construction (NUTS, adjusted MCLMC) with
unadjusted MCLMC.

Usage (in the `mclmc` conda env):
    python field_level_pmwd.py --timing                 # cost per gradient, checks
    python field_level_pmwd.py --timing --model nbody --steps 10
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from pmwd import Configuration, Cosmology, boltzmann, linear_modes, lpt, nbody, scatter
from pmwd.boltzmann import linear_power

from field_level_gaussian import FID, PRIOR_HI, PRIOR_LO

H, NS, OMEGA_B = 0.7, 0.96, 0.05


class PmwdProblem:
    def __init__(self, n=16, cell=4.0, k_noise=0.5, precond=True, model="lpt",
                 steps=10, mesh=1, seed=0, float32=True, interp_cosmo=True, n_grid=129):
        self.n, self.cell, self.d = n, cell, n**3
        self.shape = (n, n, n)
        self.model, self.precond = model, precond
        a_start = 1.0 if model == "lpt" else 1 / 16
        a_step = (1 - a_start) / steps if model == "nbody" else 1 / 64
        self.conf = Configuration(cell, self.shape, mesh_shape=mesh,
                                  float_dtype=jnp.float32 if float32 else jnp.float64,
                                  lpt_order=2,
                                  a_start=a_start, a_stop=1.0, a_nbody_maxstep=a_step)

        self.interp_cosmo = False
        if interp_cosmo:
            self._build_cosmo_table(n_grid)
            self.interp_cosmo = True

        # linear power at a = 1 on the rfft grid, fiducial cosmology
        k1 = 2 * np.pi * np.fft.fftfreq(n, d=cell)
        kh = 2 * np.pi * np.fft.rfftfreq(n, d=cell)
        k_half = jnp.asarray(np.sqrt(sum(a**2 for a in np.meshgrid(k1, k1, kh, indexing="ij"))))
        cosmo_fid = self._cosmology(*FID)
        P_fid = linear_power(k_half, 1.0, cosmo_fid, self.conf) / cell**3
        P_fid = jnp.where(k_half > 0, P_fid, 0.0)
        self.N = float(linear_power(jnp.asarray(k_noise), 1.0, cosmo_fid, self.conf)) / cell**3
        self.c = jnp.sqrt(self.N / (P_fid + self.N)) if precond else jnp.ones_like(P_fid)

        rng = np.random.default_rng(seed)
        self.s_true = rng.standard_normal(self.shape)
        self.delta_true = np.asarray(self.forward(jnp.asarray(self.s_true), *FID))
        self.data = self.delta_true + np.sqrt(self.N) * rng.standard_normal(self.shape)

    def _cosmology_unit(self, Om):
        """pmwd cosmology with tables, at A_s = 1e-9."""
        cosmo = Cosmology(self.conf, A_s_1e9=1.0, n_s=NS, Omega_m=Om, Omega_b=OMEGA_B, h=H)
        return boltzmann(cosmo, self.conf)

    def _build_cosmo_table(self, n_grid):
        # grid extends 2 cells past the prior so the 4-point stencil stays inside
        dx = (PRIOR_HI[0] - PRIOR_LO[0]) / (n_grid - 5)
        self.om_grid0, self.om_dx = PRIOR_LO[0] - 2 * dx, dx
        oms = self.om_grid0 + dx * jnp.arange(n_grid)
        stacked = jax.jit(jax.vmap(self._cosmology_unit))(oms)
        self.cosmo_leaves, self.cosmo_treedef = jax.tree_util.tree_flatten(stacked)
        self.n_grid = n_grid

    def _cosmology_interp(self, Om):
        x = (Om - self.om_grid0) / self.om_dx
        i = jnp.clip(jnp.floor(x).astype(int), 1, self.n_grid - 3)
        t = x - i
        w = jnp.array([(-t + 2 * t**2 - t**3) / 2, (2 - 5 * t**2 + 3 * t**3) / 2,
                       (t + 4 * t**2 - 3 * t**3) / 2, (-t**2 + t**3) / 2])
        leaves = [jnp.tensordot(w, jax.lax.dynamic_slice_in_dim(l, i - 1, 4), axes=1)
                  for l in self.cosmo_leaves]
        cosmo = jax.tree_util.tree_unflatten(self.cosmo_treedef, leaves)
        return cosmo.replace(Omega_m=Om)

    def _cosmology(self, Om, s8):
        cosmo = (self._cosmology_interp(Om) if self.interp_cosmo
                 else self._cosmology_unit(Om))
        # Transfer and growth tables do not depend on A_s, and P_lin is
        # proportional to A_s, so rescaling A_s sets sigma_8 exactly.
        return cosmo.replace(A_s_1e9=(s8 / cosmo.sigma8) ** 2)

    def forward(self, s, Om, s8):
        """Whitened real-space modes s -> final overdensity on the grid."""
        cosmo = self._cosmology(Om, s8)
        modes = linear_modes(s.astype(self.conf.float_dtype), cosmo, self.conf)
        ptcl, obsvbl = lpt(modes, cosmo, self.conf)
        if self.model == "nbody":
            ptcl, obsvbl = nbody(ptcl, obsvbl, cosmo, self.conf)
        return (scatter(ptcl, self.conf) - 1.0).astype(jnp.float64)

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
        delta = self.forward(s, Om, s8)
        return (-0.5 * jnp.sum(s**2) - 0.5 * jnp.sum((self.data - delta) ** 2) / self.N
                + logjac)

    def observables(self, q):
        s, theta, _ = self.unpack(q)
        return jnp.concatenate([s.ravel(), theta])

    def initial_position(self, key):
        return jnp.concatenate([jax.random.normal(key, (self.d,)), jnp.zeros(2)])

    def q_true(self):
        """Sampling coordinates of the true initial field and cosmology."""
        z = jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(self.s_true), norm="ortho") / self.c,
                           s=self.shape, norm="ortho")
        sig = (FID - PRIOR_LO) / (PRIOR_HI - PRIOR_LO)
        return jnp.concatenate([z.ravel(), jnp.log(sig / (1 - sig))])


def timing(prob, n_calls=10):
    t = time.time()
    f = jax.jit(prob.logdensity)
    g = jax.jit(jax.value_and_grad(prob.logdensity))
    q0 = prob.q_true()
    v = f(q0).block_until_ready()
    t_compile_f = time.time() - t
    t = time.time()
    v, gr = g(q0)
    gr.block_until_ready()
    t_compile_g = time.time() - t
    t = time.time()
    for _ in range(n_calls):
        v, gr = g(q0)
    gr.block_until_ready()
    t_grad = (time.time() - t) / n_calls

    # finite-difference check of the theta gradient
    fd = []
    for i in (-2, -1):
        h = 1e-3
        e = jnp.zeros_like(q0).at[i].set(h)
        fd.append(float((f(q0 + e) - f(q0 - e)) / (2 * h)))
    # log density should be higher at the truth than at a shifted cosmology
    shifted = q0.at[-2:].add(jnp.array([0.5, -0.5]))
    return dict(t_compile_f=t_compile_f, t_compile_g=t_compile_g, t_grad=t_grad,
                logp_true=float(v), logp_shifted=float(f(shifted)),
                grad_theta=np.asarray(gr[-2:]), fd_theta=np.array(fd),
                grad_finite=bool(jnp.isfinite(gr).all()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--model", choices=["lpt", "nbody"], default="lpt")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--mesh", type=int, default=1, help="PM mesh / particle grid ratio")
    ap.add_argument("--float64", action="store_true", help="particles in float64")
    ap.add_argument("--exact-cosmo", action="store_true",
                    help="differentiate pmwd's Boltzmann solver instead of interpolating")
    args = ap.parse_args()

    t0 = time.time()
    prob = PmwdProblem(n=args.n, model=args.model, steps=args.steps, mesh=args.mesh,
                       float32=not args.float64, interp_cosmo=not args.exact_cosmo)
    desc = args.model + (f", {args.steps} PM steps from a = 1/16" if args.model == "nbody" else "")
    print(f"grid {args.n}^3 x {prob.cell} Mpc/h, d = {prob.d + 2}, model: {desc}, "
          f"mesh x{args.mesh}, {'float64' if args.float64 else 'float32'} particles, "
          f"cosmology {'exact' if args.exact_cosmo else 'interpolated'}  "
          f"[{time.time() - t0:.1f}s setup]")
    print(f"true field: std(delta) = {prob.delta_true.std():.3f}, "
          f"min/max = {prob.delta_true.min():.2f}/{prob.delta_true.max():.2f}; "
          f"noise std/voxel = {np.sqrt(prob.N):.3f}")
    if args.timing:
        r = timing(prob)
        print(f"compile: logdensity {r['t_compile_f']:.1f}s, gradient {r['t_compile_g']:.1f}s")
        print(f"gradient: {r['t_grad'] * 1e3:.1f} ms per call, finite = {r['grad_finite']}")
        print(f"theta gradient: autodiff {r['grad_theta']}, finite diff {r['fd_theta']}")
        print(f"log density at truth {r['logp_true']:.1f}, at shifted theta {r['logp_shifted']:.1f}")
