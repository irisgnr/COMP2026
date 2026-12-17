# MCLMC vs NUTS on 2D lattice φ⁴

A partial reproduction of the lattice field theory benchmark in Robnik & Seljak,
*Fluctuation without dissipation: Microcanonical Langevin Monte Carlo*
([arXiv:2303.18221](https://arxiv.org/abs/2303.18221), Sec. 7.1), using BlackJAX's MCLMC
and NumPyro's NUTS on CPU at L = 16 and L = 32.

## Summary

- **With equilibrated starts at L = 32, MCLMC is about 7× more efficient than NUTS** per
  gradient evaluation for λ = 4.0–4.5. That holds at the critical point λ_c ≈ 4.25 too,
  for both metrics used, and both with and without tuning/warmup cost (Table 1, Fig. 1).
- **The advantage grows with lattice size away from λ_c.** At λ ≥ 4.5, sampling only, it
  goes from 3–5× at L = 16 to 7.5–8× at L = 32 (Table 3). MCLMC's efficiency stays roughly
  flat as L grows, while NUTS needs longer trajectories (about 15–20 gradients per sample
  at L = 16, about 34–44 at L = 32).
- **The starting state matters a lot at and below λ_c.** From random starts, MCLMC appeared
  to lose most of its advantage at λ_c (2.5×), and NUTS varied 8× between seeds at
  λ = 4.0. From equilibrated starts both effects disappear (Table 2, Fig. 2).
- **Compared with the paper:** the shape agrees. The ratio is flat across λ, there's no
  MCLMC-specific dip at λ_c, MCLMC is roughly independent of L, and NUTS degrades with L.
  The size doesn't match yet. The paper reports 10–100× at L = 64 sampling only (we
  measured L = 32), and **≥ 40× including tuning**, where we get about 7×. The gap
  including tuning most likely comes from MCLMC's tuning cost in this setup (see
  [Comparison with the paper](#comparison-with-the-paper)).

## Setup

| | |
|---|---|
| Target | p(φ) ∝ exp(−S[φ]), S = Σᵢⱼ 2φᵢⱼ(2φᵢⱼ − φᵢ₊₁,ⱼ − φᵢ,ⱼ₊₁) + m²φᵢⱼ² + λφᵢⱼ⁴, periodic, m² = −4 (paper Eq. 20), λ_c ≈ 4.25 |
| Lattices | L = 16 (d = 256), L = 32 (d = 1024) |
| MCLMC | BlackJAX 1.7.1 `mclmc`, isokinetic McLachlan (minimal-norm) integrator, 2 gradients per step. Tuned per chain with `mclmc_find_L_and_step_size` (energy-error target 5·10⁻⁴ per dimension, no preconditioning). Tuning budget fixed at 600·(L/16) steps, so it does not grow with the number of samples. |
| NUTS | NumPyro 0.22 defaults (diagonal mass-matrix adaptation), 500 warmup iterations. Gradients counted as leapfrog steps. |
| Chains per run | 8 per sampler: MCLMC 20 000·(L/16) steps, NUTS 5 000·(L/16) samples |
| Reference ("truth") | 16 NUTS chains × 10 000·(L/16) samples, 1 000 warmup, one run per λ. Estimated relative error of the slowest (k = 0) mode ≤ 2 % in every run. Cached in `ref_cache/`. |
| Starts | *random*: φᵢⱼ ~ N(0, 1). *Equilibrated*: final states of the reference chains, a different subset per seed. |
| Hardware | Windows laptop CPU, float64 |

### Efficiency metrics

All are reported as effective samples (ESS) per gradient evaluation, either for sampling
only or including MCLMC tuning / NUTS warmup.

1. **b₂ (paper's metric).** b₂² is the relative error of the running ⟨|φ̃ₖ|²⟩ against the
   reference, squared and averaged over Fourier modes, then averaged over chains. The
   metric records the first time b₂ < 0.1, which corresponds to ESS = 2/b₂² = 200.
   - *all modes*: the paper's version.
   - *bulk*: the same with the k = 0 mode excluded. In practice it is identical to
     *all modes* in every run.
2. **Magnetization ESS.** The integrated autocorrelation ESS of |φ̃₀|² = L²φ̄² (Sokal
   windowing, c = 5), summed over chains. This is the slow collective mode that critical
   slowing down affects.

### Validation

On the free field (λ = 0, m² = 0.5), where the power spectrum is known exactly, BlackJAX
MCLMC and the NumPy implementation in `mclmc.py` agree:

- At identical ε and L, sampling-only ESS per gradient is 0.44 (BlackJAX) vs 0.48 (NumPy).
- Both reproduce every mode of the exact power spectrum to within 2.8 %.
- The NumPy tuner picks a similar ε but costs about 10× more gradients (11 800 vs 1 200).

## Results

### Table 1: L = 32, equilibrated starts, 3 seeds per λ

MCLMC / NUTS efficiency ratio, mean (min–max over seeds).

| λ | bulk b₂, sampling only | bulk b₂, incl. tuning | magnetization, sampling only | magnetization, incl. tuning |
|---|---|---|---|---|
| 4.0 | 6.3 (3.1–8.3) | 6.2 (4.9–7.1) | 6.8 (5.3–8.3) | 7.0 (5.4–8.4) |
| 4.25 (λ_c) | 7.0 (3.0–13.0) | 6.7 (4.5–9.3) | 7.0 (6.3–8.1) | 7.1 (6.5–8.2) |
| 4.5 | 7.7 (7.4–8.0) | 7.7 (7.6–7.8) | 6.4 (6.1–6.7) | 6.6 (6.3–6.8) |

![MCLMC/NUTS ratio vs lambda, L = 32, equilibrated starts](phi4_L32_equil_ratio.png)

*Fig. 1. MCLMC/NUTS ratio at L = 32 with equilibrated starts. Bars show min–max over 3 seeds.*

The magnetization metric is stable everywhere (seed-to-seed sd ≤ 1.2). The b₂ metric is
stable away from λ_c (sd 0.3 at λ = 4.5) but noisy at λ_c even in equilibrium (sd 4.3),
because both samplers' first-crossing times vary there.

Both samplers do slow down at λ_c on the magnetization. From λ = 4.5 to 4.25, MCLMC drops
from 0.0020 to 0.0012 ESS per gradient and NUTS from 0.0003 to 0.0002. They drop by about
the same proportion, so the ratio stays flat.

### Table 2: effect of the starting state (L = 32, 3 seeds)

Sampling-only ESS per gradient, mean (min–max).

| λ | start | MCLMC, bulk b₂ | NUTS, bulk b₂ | MCLMC, magnetization | NUTS, magnetization | ratio, bulk |
|---|---|---|---|---|---|---|
| 4.0 | random | 0.042 (0.028–0.052) | 0.012 (**0.003–0.024**) | 0.0040 | 0.0009 | 7.1 (1.2–14.5) |
| 4.0 | equilibrated | **0.157** (0.105–0.228) | 0.027 (0.017–0.034) | 0.0053 | 0.0008 | 6.3 (3.1–8.3) |
| 4.25 | random | 0.054 (0.043–0.066) | 0.021 (0.021–0.022) | 0.0011 | 0.0002 | **2.5** (2.1–3.0) |
| 4.25 | equilibrated | **0.108** (0.052–0.154) | 0.019 (0.009–0.030) | 0.0012 | 0.0002 | 7.0 (3.0–13.0) |

![ESS per gradient, random vs equilibrated starts](phi4_L32_start_effect.png)

*Fig. 2. Random (open) vs equilibrated (filled) starts at L = 32.*

From random starts, part of each measured run is still spent relaxing out of the initial
noise. Below λ_c the field orders, so a random start breaks into domains separated by
walls, and those walls disappear slowly. This affects many long-wavelength modes, not just
k = 0. Two observations support this explanation, though it is not verified directly (for
example by looking at configurations):

- NUTS's seed-to-seed spread at λ = 4.0 collapses from 8× to 2× with equilibrated starts.
- MCLMC's bulk efficiency rises 2–4× with equilibrated starts.

### Table 3: lattice-size dependence (λ ≥ 4.5, random starts, 1 seed, all-modes b₂)

ESS per gradient, sampling only.

| λ | MCLMC, L = 16 | MCLMC, L = 32 | NUTS, L = 16 | NUTS, L = 32 | ratio, L = 16 (sampling / incl. tuning) | ratio, L = 32 (sampling / incl. tuning) |
|---|---|---|---|---|---|---|
| 6.0 | 0.198 | 0.250 | 0.060 | 0.033 | 3.3 / 6.8 | 7.5 / 7.6 |
| 5.0 | 0.189 | 0.210 | 0.052 | 0.026 | 3.7 / 7.1 | 8.2 / 8.1 |
| 4.5 | 0.127 | 0.190 | 0.024 | 0.024 | 5.4 / 7.4 | 8.0 / 7.7 |

At λ = 4.5 the L = 32 single-seed random-start result (8.0 / 7.7) agrees with the 3-seed
equilibrated result in Table 1 (7.7 / 7.7). This suggests random starts are harmless in
the disordered phase.

![L = 16 and L = 32, all lambda, single seed](benchmark_L16_L32.png)

*Fig. 3. L = 16 vs L = 32 for all λ from the first (single-seed, random-start) runs. The
λ ≤ 4.25 points at L = 32 in this figure are superseded by Tables 1–2.*

## Comparison with the paper

| | Paper (2303.18221, Sec. 7.1) | This study |
|---|---|---|
| Action, m² = −4, λ_c = 4.25 | ✓ | ✓ |
| Metric | b₂ on ⟨\|φ̃ₖ\|²⟩, gradients until b₂ = 0.1 | same, plus the magnetization ESS |
| Reference | "a very long NUTS run" | 16 × 10–20 k NUTS samples per λ |
| Starts | annealing from high λ: each λ starts from the previous λ's final state | random or equilibrated starts |
| λ values benchmarked | "above the phase transition (λ̄ ≥ 1)" | 4.0, 4.25, 4.5 (plus 5.0 and 6.0 single-seed) |
| Lattices | 8, 16, 32, 64 | 16, 32 |
| Baselines | NUTS and HMC (NumPyro) | NUTS only |
| MCLMC independent of λ and L | ✓ | roughly, for b₂ at λ ≥ 4.5. On the magnetization, MCLMC also slows down at λ_c (as much as NUTS). |
| NUTS scaling | ESS ∝ L^(−1/2) | 1.8–2× drop from L = 16 to 32 at λ = 5–6 (L^(−1/2) predicts 1.4×). Flat at λ = 4.5. |
| Advantage, sampling only | 10–100× at L = 64 | 7–8× at L = 32 |
| Advantage, incl. tuning | ≥ 40× at L = 64 | ≈ 7× at L = 32, barely changed from L = 16 |

Notes on the comparison:

- **λ̄ is not defined in the paper's text.** If it is the finite-size-scaled coupling
  L(λ − λ_c)/λ_c (the convention in `rescaled()` in `mclmc.py`), the paper's benchmark
  covers λ ≳ 4.38 at L = 32, so our λ = 4.25 and 4.0 lie outside its range.
- **The gap including tuning.** Here, MCLMC tuning from scratch costs more gradients than
  MCLMC's whole sampling run up to b₂ = 0.1, so it dominates the cost. The paper reports
  tuning as "around 10 % of the sampling time" and anneals, so each λ starts from an
  already-equilibrated state with nearby parameters. Reusing tuned parameters across
  chains, or annealing, would likely move our number toward theirs. That's untested.
- **Size of the advantage.** The paper's 10–100× is at L = 64. If the ratio keeps growing
  about 2× per doubling of L, as between L = 16 and 32, L = 64 would land near 11–16×,
  the low end of the paper's range. That is an extrapolation, not a measurement.

## Lessons for this kind of benchmark

1. **State the starting convention.** Random-start results at and below λ_c measure
   burn-in as well as mixing, and gave a misleading 2.5× at λ_c here.
2. **A first-crossing metric is noisy.** "First time b₂ < 0.1" with 8 chains varied up
   to 4× between seeds at λ_c, even in equilibrium. An autocorrelation ESS of the slowest
   observable is much more stable. Use both, or more chains for b₂.
3. **Tuning cost can dominate MCLMC's total.** BlackJAX spends a fixed fraction of its
   `num_steps` argument on tuning, so the "incl. tuning" number depends on how many
   samples you request. Here the tuning budget is fixed explicitly.
4. **A hypothesis that was ruled out:** that the slow k = 0 mode alone was making b₂
   noisy. Excluding it changed nothing.

## Limitations

- Only two lattice sizes and 3 seeds per point. The λ ≥ 5 rows are single-seed and
  random-start.
- One reference run per λ. Different reference runs gave the same autocorrelation time at
  λ_c (206–208 samples).
- No HMC baseline, no annealing protocol, and MCLMC tuning not optimized for cost.
- CPU only. L = 64 (the paper's headline size) would need roughly 10+ hours for the
  references on this machine.

## Reproducing

From `agentic/06_statistics/` in the `mclmc` conda env (JAX 0.11, NumPyro 0.22,
BlackJAX 1.7.1). Times are wall-clock on this CPU.

The first-pass runs and the later runs use different random keys for the NUTS
references. So rerunning reproduces the numbers statistically, not digit for digit.

```bash
# L = 16, full scan + free-field cross-check (~22 min)
python benchmark_phi4.py
# L = 32, single seed, lambda 6.0 and 5.0 (~1.6 h). The original run used the default
# scan and was stopped after lambda = 5.0; its output is benchmark_L32.log
python benchmark_phi4.py --L 32 --skip-crosscheck --lams 6.0,5.0 --tag _high
# L = 32, single seed, lambda 4.5-4.0 (~1 h)
python benchmark_phi4.py --L 32 --skip-crosscheck --lams 4.5,4.25,4.0 --tag _crit
# L = 32, random starts, 3 seeds, split metric (~60 min)
python benchmark_phi4.py --L 32 --skip-crosscheck --lams 4.25,4.0 --seeds 3 --tag _split
# L = 32, equilibrated starts, 3 seeds (~35 min and ~100 min; references cached afterwards)
python benchmark_phi4.py --L 32 --skip-crosscheck --lams 4.0 --seeds 3 --equil-start --tag _equil
python benchmark_phi4.py --L 32 --skip-crosscheck --lams 4.5,4.25 --seeds 3 --equil-start --tag _equil2
# figures
python plot_scaling.py          # benchmark_L16_L32.png
python plot_phi4_summary.py     # phi4_L32_equil_ratio.png, phi4_L32_start_effect.png
```

## Files

| File | Contents |
|---|---|
| `mclmc.py` | NumPy MCLMC, φ⁴ action, b₂ metric, autocorrelation tools |
| `benchmark_phi4.py` | BlackJAX MCLMC vs NumPyro NUTS benchmark and free-field cross-check |
| `plot_scaling.py`, `plot_phi4_summary.py` | figures in this report |
| `benchmark_L16.*`, `benchmark_L32.log`, `benchmark_L32_crit.*` | first-pass single-seed runs (random starts) |
| `benchmark_L32_split.*` | L = 32, random starts, 3 seeds, split metric |
| `benchmark_L32_equil.*`, `benchmark_L32_equil2.*` | L = 32, equilibrated starts, 3 seeds |
| `ref_cache/` | cached NUTS references for L = 32, λ = 4.0, 4.25, 4.5 |
