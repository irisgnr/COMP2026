"""
Field-level inference on CAMELS IllustrisTNG N-body maps (the data of ../09_CNN), with a
differentiable pmwd forward model, sampled with MCLMC; to be compared with the CNN.

Data: one 2D total-matter map, 256^2 pixels over 25 Mpc/h, a projection through a 5 Mpc/h slab of
a CAMELS N-body simulation (mass per pixel, Msun/h). Only Fourier modes with |k| < k_max are used,
plus the mean (k = 0), which carries Omega_m directly: mean mass per pixel = Omega_m rho_crit
V_pixel (1 + delta_slab).

Model: the whole 25 Mpc/h box in 3D, n^3 whitened initial modes (default 20^3, 1.25 Mpc/h cells,
so the slab is exactly 4 cells thick) plus (Omega_m, sigma_8) with the CAMELS LH priors
U[0.1, 0.5] x U[0.6, 1.0]. pmwd 2LPT (default) or PM N-body to z = 0, CIC to the grid, average over
the slab's 4 cells, 2D FFT, in-plane CIC window divided out, modes with |k| < k_max kept.
Other cosmological parameters are CAMELS's: Omega_b = 0.049, h = 0.6711, n_s = 0.9624.

The model cannot reproduce CAMELS exactly (2LPT or coarse PM vs a full N-body code), even at
k < k_max. Two corrections, both calibrated on the CAMELS CV set (27 simulations at the fiducial
cosmology Omega_m = 0.3, sigma_8 = 0.8):
  - transfer T(|k|) = sqrt(P_CAMELS / P_model) per |k| shell, at the fiducial cosmology, multiplies
    the model's modes;
  - model-error noise: each mode gets Gaussian error with variance eps^2 P_CAMELS(|k|)
    (default eps = 0.1, i.e. 10% of the mode's typical amplitude), and the mean gets
    eps * (scatter of the slab mean between CV maps).
Calibrating on the CV set and then testing on CV maps is circular for the transfer function; the
coverage of the truth across CV maps tests whether eps is large enough.

Usage (in the `mclmc` conda env):
    python field_level_camels.py --calibrate              # transfer function, error model
    python field_level_camels.py --mock                   # self-test on a pmwd mock map
    python field_level_camels.py --cv 0                   # CV simulation 0, its map 0
"""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from pmwd import Configuration, Cosmology, boltzmann, linear_modes, lpt, nbody, scatter

HERE = Path(__file__).resolve().parent
CNN_DIR = HERE.parent / "09_CNN"
MAPS_CV = CNN_DIR / "Maps_Mtot_Nbody_IllustrisTNG_CV_z=0.00.npy"
CALIB = HERE / "camels_calibration.npz"

BOX, NPIX_MAP, SLAB = 25.0, 256, 5.0          # Mpc/h, pixels, Mpc/h
RHO_PIX = 2.775e11 * (BOX / NPIX_MAP) ** 2 * SLAB   # mass per pixel per unit Omega_m (Msun/h)
OMEGA_B, H, NS = 0.049, 0.6711, 0.9624
PRIOR_LO = np.array([0.1, 0.6])               # CAMELS LH priors on (Omega_m, sigma_8)
PRIOR_HI = np.array([0.5, 1.0])
FID = np.array([0.3, 0.8])
MAPS_PER_SIM = 15


class CamelsProblem:
    def __init__(self, n=20, kmax=1.0, model="lpt", steps=10, eps=0.1, n_grid=129, mesh=1):
        self.n, self.d, self.kmax, self.model, self.eps = n, n**3, kmax, model, eps
        self.mesh, self.steps = mesh, steps
        self.shape = (n, n, n)
        cell = BOX / n
        self.slab_cells = int(round(SLAB / cell))
        assert abs(self.slab_cells * cell - SLAB) < 1e-9, "slab must be a whole number of cells"
        a_start = 1.0 if model == "lpt" else 1 / 16
        a_step = (1 - a_start) / steps if model == "nbody" else 1 / 64
        self.conf = Configuration(cell, self.shape, mesh_shape=mesh, float_dtype=jnp.float32,
                                  lpt_order=2, a_start=a_start, a_stop=1.0,
                                  a_nbody_maxstep=a_step)

        # 2D modes kept: |k| < kmax, one of each +-k pair (rfft2 half plane), plus k = 0
        ix = np.fft.fftfreq(n, 1 / n).round().astype(int)
        iy = np.arange(n // 2 + 1)
        NX, NY = np.meshgrid(ix, iy, indexing="ij")
        kk = 2 * np.pi / BOX * np.sqrt(NX**2 + NY**2)
        keep = (kk < kmax) & ((NY > 0) | (NX >= 0))
        self.ix, self.iy = NX[keep], NY[keep]
        self.n2 = self.ix**2 + self.iy**2                       # shell label |n|^2
        self.is0 = self.n2 == 0
        self.sel = (jnp.asarray(np.where(keep)[0]), jnp.asarray(np.where(keep)[1]))
        sinc = lambda x: np.sinc(x / np.pi)                     # sin(x) / x
        kx, ky = 2 * np.pi / BOX * self.ix, 2 * np.pi / BOX * self.iy
        self.window = jnp.asarray((sinc(kx * cell / 2) * sinc(ky * cell / 2)) ** 2)
        self.shells = np.unique(self.n2[~self.is0])
        self.n_modes = int(keep.sum())

        self._build_cosmo_table(n_grid)
        self.T = jnp.ones(self.n_modes)
        self.w = jnp.ones(self.n_modes)                          # 1 / error variance weights
        self.data = None

    # ---------------- cosmology (tables interpolated in Omega_m, A_s rescaled for sigma_8)
    def _cosmology_unit(self, Om):
        cosmo = Cosmology(self.conf, A_s_1e9=1.0, n_s=NS, Omega_m=Om, Omega_b=OMEGA_B, h=H)
        return boltzmann(cosmo, self.conf)

    def _build_cosmo_table(self, n_grid):
        dx = (PRIOR_HI[0] - PRIOR_LO[0]) / (n_grid - 5)
        self.om0, self.om_dx = PRIOR_LO[0] - 2 * dx, dx
        stacked = jax.jit(jax.vmap(self._cosmology_unit))(self.om0 + dx * jnp.arange(n_grid))
        self.cosmo_leaves, self.cosmo_treedef = jax.tree_util.tree_flatten(stacked)
        self.n_grid = n_grid

    def _cosmology(self, Om, s8):
        x = (Om - self.om0) / self.om_dx
        i = jnp.clip(jnp.floor(x).astype(int), 1, self.n_grid - 3)
        t = x - i
        w = jnp.array([(-t + 2 * t**2 - t**3) / 2, (2 - 5 * t**2 + 3 * t**3) / 2,
                       (t + 4 * t**2 - 3 * t**3) / 2, (-t**2 + t**3) / 2])
        leaves = [jnp.tensordot(w, jax.lax.dynamic_slice_in_dim(l, i - 1, 4), axes=1)
                  for l in self.cosmo_leaves]
        cosmo = jax.tree_util.tree_unflatten(self.cosmo_treedef, leaves).replace(Omega_m=Om)
        return cosmo.replace(A_s_1e9=(s8 / cosmo.sigma8) ** 2)

    # ---------------- forward model
    def model_modes(self, s, Om, s8, corrected=True):
        """Whitened 3D modes s -> kept 2D Fourier modes of (map / RHO_PIX)."""
        cosmo = self._cosmology(Om, s8)
        ptcl, obsvbl = lpt(linear_modes(s.astype(jnp.float32), cosmo, self.conf), cosmo, self.conf)
        if self.model == "nbody":
            ptcl, obsvbl = nbody(ptcl, obsvbl, cosmo, self.conf)
        rho = scatter(ptcl, self.conf).astype(jnp.float64)        # mean 1 over the box
        rho = rho.reshape(self.n, self.mesh, self.n, self.mesh, self.n, self.mesh).mean((1, 3, 5))
        slab = rho[:self.slab_cells].mean(axis=0)                  # 1 + delta, slab average
        c = jnp.fft.rfft2(slab)[self.sel] / self.n**2 / self.window
        return Om * c * (self.T if corrected else 1.0)

    def data_modes(self, m):
        """256^2 CAMELS map (Msun/h per pixel) -> the same kept Fourier modes of map / RHO_PIX."""
        C = np.fft.rfft2(np.asarray(m, np.float64) / RHO_PIX) / NPIX_MAP**2
        return jnp.asarray(C[self.ix % NPIX_MAP, self.iy])

    # ---------------- calibration on the CV set
    def calibrate(self, cv_maps, n_real=64, seed=0):
        Cd = np.stack([np.asarray(self.data_modes(m)) for m in cv_maps])
        f = jax.jit(lambda s: self.model_modes(s, FID[0], FID[1], corrected=False))
        rng = np.random.default_rng(seed)
        Cm = np.stack([np.asarray(f(jnp.asarray(rng.standard_normal(self.shape))))
                       for _ in range(n_real)])
        Pd = np.zeros(self.n_modes)
        T = np.ones(self.n_modes)
        rows = []
        for sh in self.shells:
            m = self.n2 == sh
            pd, pm = np.mean(np.abs(Cd[:, m]) ** 2), np.mean(np.abs(Cm[:, m]) ** 2)
            Pd[m], T[m] = pd, np.sqrt(pd / pm)
            rows.append((2 * np.pi / BOX * np.sqrt(sh), int(m.sum()), pd, pm, np.sqrt(pd / pm)))
        c0d, c0m = Cd[:, self.is0].real.ravel(), Cm[:, self.is0].real.ravel()
        var0 = c0d.var()
        np.savez(CALIB, n=self.n, kmax=self.kmax, model=self.model, mesh=self.mesh, steps=self.steps,
                 T=T, Pd=Pd, var0=var0)
        return rows, (c0d.mean(), c0d.std(), c0m.mean(), c0m.std())

    def load_calibration(self, path=CALIB):
        c = np.load(path)
        assert (int(c["n"]) == self.n and float(c["kmax"]) == self.kmax and str(c["model"]) == self.model
                and int(c["mesh"]) == self.mesh and int(c["steps"]) == self.steps), \
            "calibration was made for another setup: rerun --calibrate"
        var = np.where(self.is0, float(c["var0"]), c["Pd"])
        self.T = jnp.asarray(c["T"])
        # complex mode: E|e|^2 = eps^2 P, real and imaginary parts each half -> log L = -|r|^2 / (eps^2 P)
        # k = 0 is real: log L = -r^2 / (2 eps^2 var0)
        self.w = jnp.asarray(np.where(self.is0, 0.5, 1.0) / (self.eps**2 * var))

    # ---------------- posterior
    def unpack(self, q):
        sig = jax.nn.sigmoid(q[-2:])
        theta = PRIOR_LO + (PRIOR_HI - PRIOR_LO) * sig
        logjac = jnp.sum(jnp.log(PRIOR_HI - PRIOR_LO) + jnp.log(sig) + jnp.log1p(-sig))
        return q[:-2].reshape(self.shape), theta, logjac

    def logdensity(self, q):
        s, (Om, s8), logjac = self.unpack(q)
        r = self.data - self.model_modes(s, Om, s8)
        return -0.5 * jnp.sum(s**2) - jnp.sum(self.w * jnp.abs(r) ** 2) + logjac

    def observables(self, q):
        s, theta, _ = self.unpack(q)
        return jnp.concatenate([s.ravel(), theta])

    def initial_position(self, key):
        return jnp.concatenate([jax.random.normal(key, (self.d,)), jnp.zeros(2)])

    def set_mock(self, theta=FID, seed=1):
        """Data drawn from the model itself (incl. the error model): a self-consistency test."""
        rng = np.random.default_rng(seed)
        s = jnp.asarray(rng.standard_normal(self.shape))
        c = np.asarray(self.model_modes(s, *theta))
        sd = np.sqrt(0.5 / np.asarray(self.w))            # per real component
        noise = sd * (rng.standard_normal(self.n_modes) + 1j * rng.standard_normal(self.n_modes))
        noise[self.is0] = noise[self.is0].real * np.sqrt(2)  # k = 0: real, var 1 / (2 w)
        self.data = jnp.asarray(c + noise)


def load_cv_map(sim, j=0):
    m = np.load(MAPS_CV, mmap_mode="r")
    return np.asarray(m[sim * MAPS_PER_SIM + j])


def run_chains(prob, n_chains, n_samples, seed=0):
    from field_level_gaussian import run_mclmc
    from mclmc import integrated_autocorr_time
    record = lambda q: prob.unpack(q)[1]
    out = []
    for c, k in enumerate(jax.random.split(jax.random.PRNGKey(seed), n_chains)):
        t = time.time()
        r = run_mclmc(prob, None, None, k, n_samples, energy_check=True, record=record,
                      check_threshold=1e-4, monitor_block=1000)
        th = r["rec"][len(r["rec"]) // 10:]
        tau = [integrated_autocorr_time(th[:, j]) for j in range(2)]
        print(f"  chain {c}: eps {r['eps']:.3f}, L {r['L']:.1f}, <dE^2>/d {r['energy_var']:.1e}, "
              f"shrinks {r['shrinks']}; Om {th[:, 0].mean():.3f} +- {th[:, 0].std():.3f}, "
              f"s8 {th[:, 1].mean():.3f} +- {th[:, 1].std():.3f}; tau {tau[0]:.0f}, {tau[1]:.0f}; "
              f"grads {r['grads_cum'][-1]} + {r['warm_grads']}  [{time.time() - t:.0f}s]", flush=True)
        out.append(th)
    th = np.concatenate(out)
    print(f"  pooled: Om {th[:, 0].mean():.4f} +- {th[:, 0].std():.4f}, "
          f"s8 {th[:, 1].mean():.4f} +- {th[:, 1].std():.4f}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--kmax", type=float, default=1.0)
    ap.add_argument("--model", choices=["lpt", "nbody"], default="lpt")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--mesh", type=int, default=1, help="PM mesh / particle grid ratio")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--cv", type=int, nargs="*", default=None, help="CV simulation indices")
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--timing", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    prob = CamelsProblem(n=args.n, kmax=args.kmax, model=args.model, steps=args.steps, eps=args.eps,
                         mesh=args.mesh)
    print(f"box {BOX} Mpc/h, {args.n}^3 modes ({BOX / args.n:.3f} Mpc/h cells, slab "
          f"{prob.slab_cells} cells), {args.model}; {prob.n_modes} 2D modes with |k| < {args.kmax} "
          f"h/Mpc; eps = {args.eps}  [{time.time() - t0:.0f}s setup]", flush=True)

    if args.calibrate:
        cv = np.load(MAPS_CV)
        rows, c0 = prob.calibrate(cv)
        print(f"calibration on {len(cv)} CV maps vs 64 model realizations at the fiducial cosmology")
        print(f"  {'k [h/Mpc]':>10} {'modes':>6} {'P_CAMELS':>10} {'P_model':>10} {'T':>6}")
        for k, nm, pd, pm, T in rows:
            print(f"  {k:10.3f} {nm:6d} {pd:10.3e} {pm:10.3e} {T:6.3f}")
        print(f"  mean (k = 0): CAMELS {c0[0]:.4f} +- {c0[1]:.4f}, model {c0[2]:.4f} +- {c0[3]:.4f}")
        print(f"saved {CALIB.name}")
    else:
        prob.load_calibration()

    if args.timing:
        prob.set_mock()
        g = jax.jit(jax.value_and_grad(prob.logdensity))
        q = prob.initial_position(jax.random.PRNGKey(0))
        jax.block_until_ready(g(q))
        t = time.time()
        for _ in range(20):
            r = g(q)
        jax.block_until_ready(r)
        print(f"gradient: {(time.time() - t) / 20 * 1e3:.1f} ms")

    if args.mock:
        prob.set_mock()
        print(f"mock map from the model at Omega_m = {FID[0]}, sigma_8 = {FID[1]}", flush=True)
        run_chains(prob, args.chains, args.samples)

    for sim in args.cv or []:
        prob.data = prob.data_modes(load_cv_map(sim))
        print(f"CV simulation {sim}, map 0 (truth Omega_m = {FID[0]}, sigma_8 = {FID[1]})", flush=True)
        run_chains(prob, args.chains, args.samples)
