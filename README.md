# Sharp time and phase observables for real waves

Code and data for the paper

> P. Singh, *On Pauli's theorem: sharp time and phase observables for real waves* (manuscript).

Pauli's argument excludes a time observable that is projection valued and covariant under time translations when the
Hamiltonian is bounded from below. The paper shows that the obstruction disappears for observables that need not commute
with the imaginary unit. When states are described by real waves, with the imaginary unit represented by the temporal
Hilbert transform, multiplication by time is a covariant projection-valued time observable. Its average over the global
phase is the canonical time distribution (Kijowski's distribution for free particles). The two distributions have the
same moments but differ at the threshold of the spectrum, where the time–energy uncertainty product can fall to
0.2950531 ħ, and for estimating time shifts the projective observable attains the Fisher information 4⟨H²⟩/ħ² instead
of at most 4σ_E²/ħ². For the harmonic oscillator the same construction gives a projection-valued phase if and only if
the zero-point energy is included.

This repository reproduces every number and figure of the paper. A run from a fresh clone gives result files that are
identical to the reference outputs in `results/`, and all 131 numbers quoted in the manuscript agree with them.

![Figure 1](figures/fig1.png)
*Figure 1. (a) Projective time density ψ² and canonical density |Ψ|²; (b) total-variation distance between them;
(c) difference after smoothing and the bound of Theorem 13.*

## Quick start

```bash
git clone https://github.com/spushp/pauli-time-real-waves.git
cd pauli-time-real-waves
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs all scripts in the order below inside `results/` and moves the figures to `figures/`.
A complete run takes about 10 minutes on two CPU cores, 6 of them for the Monte Carlo runs. Options:

* `--skip-mc` reuses the Monte Carlo tables `results/mc_proj.txt` and `results/mc_can.txt`;
* `--tex path/to/uqm_time_rspa.tex` also compares every number quoted in the manuscript with the results
  (`src/check_numbers.py`, 131 checks).

The JSON result files and Monte Carlo tables in `results/` and the figures in `figures/` are the reference outputs
used in the paper. The large intermediate files (`*.npz`, `*.npy`, `*.bin`, about 30 MB) are not stored in the
repository; `run_all.py` regenerates them.

## Figures

| | |
|---|---|
| ![Figure 2](figures/fig2.png) | Figure 2. Free wave packets: arrival-time densities, threshold tails, and the minimal uncertainty product κ. |
| ![Figure 3](figures/fig3.png) | Figure 3. Time-shift estimation: Monte Carlo maximum likelihood, detector resolution, and phase noise. |
| ![Figure 4](figures/fig4.png) | Figure 4. Oscillator phase: projective and canonical distributions, circular variance for coherent states. |

## Requirements

* Python 3.10 or later with NumPy, SciPy, mpmath and Matplotlib (`requirements.txt`);
  tested with Python 3.13, NumPy 2.5, SciPy 1.18, mpmath 1.3 and Matplotlib 3.11;
* a C compiler (`gcc`) for the Monte Carlo program `src/mc_delay.c`;
* a LaTeX installation with `dvipng` (for example TeX Live) for the figures, which use Computer Modern fonts through
  Matplotlib's `text.usetex`.

## Contents

| Script | Results in the paper | Output in `results/` |
|---|---|---|
| `theorems_check.py` | Theorems 1–3 (real isometry, commutator, phase average), Corollary 5, Theorem 7 (equal moments), Proposition 8 (narrow-band limit), Theorem 13 (smoothing bound) | `theorems_check.json` |
| `threshold_check.py` | Propositions 9 and 11 (domain, uncertainty relation); real Gaussian wave, 0.301 ħ and 0.182 ħ | `threshold_check.json` |
| `kappa.py` | Theorem 12: κ = 0.295053062475 from parabolic cylinder functions, finite differences and a direct evaluation | `kappa.json` |
| `position_check.py` | Remark 2: projective position for states with positive momenta (normalization, equal moments, threshold states, minimal product κ by exact moments and by a variational minimization, smoothing bound) | `position_check.json` |
| `free_particle.py` | Section 5(a): fast and slow free wave packets, Kijowski's distribution, quantum flux; partial phase reference (section 7) | `free_particle.json`, `free_fast.npz`, `free_slow.npz` |
| `tails_asymptotic.py` | Proposition 10: threshold tails and logarithmic growth of the projective variance | `tails_asymptotic.json` |
| `oscillator.py` | Theorem 16: oscillator phase, zero-point energy, Susskind–Glogower operators, coherent states | `oscillator.json` |
| `states_check.py` | Proposition 4 (time states) and Theorem 6 (all covariant PVMs) | `states_check.json` |
| `estimation.py` | Theorem 14 (Fisher information), Proposition 15 (phase noise), detector resolution; tables for the Monte Carlo | `estimation.json`, `mc_tau.npy`, `mc_proj.bin`, `mc_can.bin` |
| `mc_delay.c` | Section 5(b): maximum-likelihood estimation of a delay from N detection times, 2000 trials per N | `mc_proj.txt`, `mc_can.txt` |
| `noise_law_check.py`, `noise_identity_check.py`, `noise_random_check.py` | Proposition 15: exact formula (5.2) and the narrow-band law (5.3) | `noise_*.json` |
| `optics_check.py` | Section 7(a): photon counting versus field-resolved detection, γ = ⟨a²⟩/⟨n⟩, Fisher information per photon | `optics_check.json` |
| `windows_check.py` | Section 7(c): Proposition 17 (temporal locality) and the complex structure of a finite window | `windows_check.json` |
| `audit_checks.py`, `audit_final.py` | independent checks of Theorems 1–3, 12, 13 and Propositions 8, 10, 11, the latter in the conventions of the paper | `audit_*.json` |
| `figure.py` | Figure 1 | `figures/fig1.pdf` |
| `figures2.py` | Figures 2 and 4 | `figures/fig2.pdf`, `figures/fig4.pdf`, `fig4_data.json` |
| `fig3.py` | Figure 3 | `figures/fig3.pdf`, `mc_results.json` |
| `check_numbers.py` | compares every number quoted in the manuscript with the result files | printed report |

`src/extra/` contains two early exploratory checks (`check_moments.py`, `check_time.py`) that are not needed for the
results of the paper.

Theorem, proposition, section and equation numbers refer to the Proceedings of the Royal Society A version of the
manuscript. The legends of figures 1 and 3 contain a theorem and an equation number; to take them from a different
version of the manuscript, set `MANUSCRIPT_AUX=path/to/manuscript.aux` before running the figure scripts.

## Conventions

* Units ħ = m = 1.
* The paper uses the Fourier transform f̂(ω) = ∫ f(τ) e^{iωτ} dτ, in which the temporal Hilbert transform H_t has the
  multiplier i sgn ω, so that H_t cos = sin. Most scripts use NumPy's convention f̂(ω) = ∫ f(τ) e^{−iωτ} dτ, in which the
  same operator (again H_t cos = sin) has the multiplier −i sgn ω. All quoted numbers are independent of the convention;
  `audit_final.py` repeats the main checks in the convention of the paper.
* In the older scripts `psi` denotes the complex wave Ψ, `a` the real wave ψ = √2 Re Ψ, and `phi` the energy amplitude c(E).

## Background

The real-wave formulation with the temporal Hilbert transform is described in

* P. Singh, On charge conservation and the continuity equation for real wavefunctions in unified quantum mechanics,
  *Next Research* **13**, 102545 (2026), https://doi.org/10.1016/j.nexres.2026.102545
* P. Singh, Quantum dynamics in real Hilbert space: Algebraic isomorphism and symplectic geometry of the Schrödinger
  equation, *Annals of Physics* **487**, 170368 (2026), https://doi.org/10.1016/j.aop.2026.170368

## Citation and license

Please cite this repository with the metadata in `CITATION.cff`; the citation of the paper will be added on publication.
The code is released under the MIT License (`LICENSE`).

Contact: Pushpendra Singh, School of Engineering, Jawaharlal Nehru University, New Delhi, India (spushp@jnu.ac.in).
