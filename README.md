# Bayesian reconstruction of a trapping potential from images of a 1D Bose–Einstein condensate

This repository reconstructs the trapping potential of a one-dimensional Bose–Einstein condensate
from blurred, pixelated and noisy images of its ground-state density. It compares two forward
models:

- **Gross–Pitaevskii (GP):** the full ground-state problem, solved with finite elements (FEniCSx).
- **Thomas–Fermi (TF):** the approximation without kinetic energy. It is solved in closed form and is
  more than an order of magnitude cheaper per inversion.

For each model the code computes the MAP estimate with a damped Gauss–Newton method, the Laplace
approximation of the posterior, and posterior samples from random-walk Metropolis. The question is
how much accuracy the cheaper TF model costs, and whether its posterior still reports that
uncertainty honestly.

## Contents

- [Experiments](#experiments)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Method](#method)
- [Reproducibility](#reproducibility)
- [License](#license)

## Experiments

### 1. Harmonic trap: verification (`inverse_harmonic.py`)

The trap is $V(x) = \omega^2 x^2 / 2$ and the only unknown is the frequency $\omega$ (true value
1.1, prior $\mathcal N(1, 0.2^2)$ truncated to $\omega > 0$ and to condensates that fit in the
domain). The synthetic data come from the
same mesh and GP model as the inversion. This is an intentional inverse crime, so that any error
can be traced to the inversion itself. The run checks:

- the sensitivity Jacobian against central finite differences,
- the convergence of Gauss–Newton,
- the agreement of the Laplace approximation with 1000 Metropolis samples.

| Case       | g      | Blur σ | Noise |
|------------|--------|--------|-------|
| `baseline` | 62.742 | 0.3    | 3 %   |

### 2. Gaussian bump: reconstruction (`inverse_bump.py`)

The trap is a harmonic trap with a Gaussian perturbation,

$$V(x) = \frac{x^2}{2} + A \exp\left(-\frac{(x - x_0)^2}{2 w^2}\right),$$

and the unknowns are $\theta = (A, x_0, w)$. The data come from the GP model on a mesh four times
finer than the inversion mesh, so the inversion does not commit an inverse crime. Every case is
inverted for five noise realisations. The baseline is also sampled with MCMC.

| Case | Changes from the baseline |
|------|---------------------------|
| `baseline` | g = 62.742, A = μ₀/4, x₀ = 1, w = 0.4, blur σ = 0.3, noise 3 %, prior factor δ = 1; MCMC |
| `g3.1371`, `g12.5484`, `g31.371`, `g62.742`, `g156.855`, `g313.71` | Interaction strength g, with the fixed amplitude A = 0.3 and one prior for every g |
| `w0.1`, `w0.2`, `w0.8` | Bump width w |
| `noise1`, `noise10` | Noise level 1 % or 10 % |
| `delta0.25`, `delta4` | Prior precision multiplied by δ |

Here μ₀ is the chemical potential of the unperturbed GP ground state. The width, noise and prior
studies include the baseline as one of their points.

## Repository structure

```
.
├── inverse_harmonic.py   # main script 1: harmonic-trap verification
├── inverse_bump.py       # main script 2: Gaussian-bump reconstruction and parameter studies
├── plot_harmonic.py      # figures of experiment 1 (called by inverse_harmonic.py)
├── plot_bump.py          # figures and tables of experiment 2 (called by inverse_bump.py)
├── forward.py            # GP ground-state solver and camera model
├── diagnostics.py        # MCMC diagnostics: effective sample size and R-hat
├── environment.yml       # conda environment
├── LICENSE
└── README.md
```

The scripts write their output to `results/` (numbers) and `figures/` (plots). Both folders are
created on the first run and are not tracked by git.

## Installation

The code needs FEniCSx (DOLFINx 0.11) with real-valued PETSc and MUMPS. The simplest way to get
it is conda (or mamba) from conda-forge:

```bash
git clone <repository-url>
cd gpe-potential-inversion
conda env create -f environment.yml
conda activate gpe-inversion
```

It has been tested on macOS with Python 3.14, DOLFINx 0.11.0, PETSc 3.25 and MPICH 5.0. The same
conda-forge packages exist for Linux. On Windows, use the Windows Subsystem for Linux (WSL).

To check the installation, run the forward solver on its own. It prints GP and TF chemical
potentials and energies for the unperturbed trap:

```bash
python forward.py
```

## Usage

Run all commands from the repository root with the environment activated.

### Harmonic-trap verification

```bash
python inverse_harmonic.py            # the baseline case, about 3 minutes
```

The script prints the recovered frequency, the credible intervals, the Jacobian check, the
Gauss–Newton iterations and the wall times. It then draws the figures.

### Gaussian-bump reconstruction

```bash
python inverse_bump.py baseline                 # one case
mpiexec -n 6 python inverse_bump.py baseline    # the same case on 6 MPI processes, identical results
python inverse_bump.py                          # every case, then the tables and study figures
```

The baseline is the most expensive case because of the MCMC: about 5 minutes on 6 processes. A
case without MCMC takes under a minute on a single process. MPI splits the noise realisations
and MCMC chains between the processes, and each process keeps a full copy of the 1D mesh. The
results do not depend on the number of processes.

To save time, the cases can also run as separate processes, with the summary drawn at the end:

```bash
for case in g3.1371 g12.5484 g31.371 g62.742 g156.855 g313.71 w0.1 w0.2 w0.8 noise1 noise10 delta0.25 delta4; do
    python inverse_bump.py "$case" &
done
mpiexec -n 6 python inverse_bump.py baseline
wait
python plot_bump.py summary paper
```

The meshes are one-dimensional, so multithreaded BLAS does not help. With several runs at once,
set `export OMP_NUM_THREADS=1` first.

### Redrawing figures without recomputing

```bash
python plot_harmonic.py               # every saved harmonic case
python plot_bump.py baseline          # the figures of one bump case
python plot_bump.py summary           # tables and study figures
python plot_bump.py paper             # the four multi-panel report figures (needs every case)
python plot_bump.py                   # everything
```

## Outputs

| Path | Content |
|------|---------|
| `results/harmonic/<case>.npz` | Data, MAP estimates, Laplace and MCMC results, Gauss–Newton history, Jacobian check, timings |
| `figures/harmonic/<case>/` | `fit`, `posterior`, `trace_gpe`, `trace_tf` |
| `results/bump/<case>.npz` | Truth, data, all realisations (MAP, covariance, errors, status), MCMC chains and diagnostics |
| `results/bump/runs.csv` | One row per case, model and noise realisation |
| `results/bump/summary.csv` | Statistics over the realisations, per case and model |
| `results/bump/map_table_<study>.tex` | LaTeX tables of the MAP estimates with Laplace standard deviations |
| `figures/bump/<case>/` | Perturbation, observations, marginal and joint posteriors, traces, potentials and densities, realisations |
| `figures/bump/<study>/` | Each quantity of a study against the varied setting (`interaction_strength`, `width`, `noise`, `prior`) |
| `figures/bump/paper/` | `baseline_reconstruction`, `interaction_strength`, `width`, `noise_prior` |

All figures are saved as PNG and PDF.

## Method

**Forward models.** On $(-L, L)$ with $L = 15$, the GP ground state solves

$$-\tfrac12 u'' + V u + g u^3 = \mu u, \qquad u(\pm L) = 0, \qquad \int u^2\,dx = 1,$$

with density $\rho = u^2$. It is computed with the normalised gradient flow (backward Euler,
Δt = 0.1) on P1 finite elements with mesh size h = 0.01. The flow stops when the energy changes by
less than $10^{-13}$. The TF density is $\rho = \max(\mu - V, 0)/g$, with μ fixed by the unit mass.
For the harmonic trap μ has a closed form. For the bump it is found exactly on the mesh by sorting
the nodal potentials.

**Domain.** The interval $(-L, L)$ stands in for the real line, so every GP and TF ground state
must have decayed well before the walls: within distance 1 of a wall its density must stay below
$10^{-6}$ times its peak (`WALL_MARGIN`, `WALL_TOL` in `forward.py`). The walls then change the
readings far less than the noise. If the true condensate does not fit, the run stops with an error.

**Observation model.** The density is blurred with a Gaussian point-spread function (σ = 0.3)
and integrated over 200 equal pixels. Gaussian noise is added with standard deviation
$\sigma_e = \eta \max_i y_i^{\text{clean}}$, where η is the noise level.

**Prior and posterior.** The prior is Gaussian with independent components, truncated to the
admissible set: ω > 0, or A > 0 and w > 0, and a condensate that fits in the domain. Gauss–Newton
steps and MCMC proposals outside this set are rejected. The negative log-posterior is
$\Phi(\theta) = \tfrac12 \lVert (G(\theta) - y)/\sigma_e \rVert^2 + \tfrac12 \lVert (\theta - \theta_0)/\sigma_{\text{prior}} \rVert^2$.

**Jacobians.** For GP, the derivative of the ground state comes from the linearised stationary
equation together with the normalisation constraint. This bordered system is solved with one LU
factorisation (MUMPS) for all parameters. For TF the derivative is analytic: the derivative of μ
is the mean of $\partial V / \partial\theta$ over the occupied nodes.

**MAP estimate.** Damped Gauss–Newton starts from the prior mean and uses the curvature
$H = J^\top J / \sigma_e^2 + \Gamma_{\text{prior}}^{-1}$. A run converges when the full step
satisfies $\sqrt{p^\top H p} \le \text{tol}$, i.e. it is smaller than `tol` posterior standard
deviations. Otherwise the step length is halved until the objective decreases. A run in which no
step length down to $2^{-30}$ decreases it is reported as a line-search failure. The bump uses
tol = 5·10⁻³: the GP objective is only accurate to about 5·10⁻⁶, so smaller steps cannot be
resolved. The harmonic case uses tol = 10⁻³.

**Uncertainty.** The Laplace approximation is $\mathcal N(\theta_{\text{MAP}}, H^{-1})$. Credible
bands of $V - V_0$ under it use 4000 draws, with draws outside the admissible set discarded.
Random-walk Metropolis starts at the MAP estimate:

- **Harmonic case:** one chain of 1000 samples with proposal standard deviation 2.38 times the
  Laplace standard deviation.
- **Bump baseline:** four chains per model. Each runs 500 adaptive warm-up steps and then keeps
  500 samples, so 2000 samples per model. During warm-up the proposal scale is tuned towards an
  acceptance rate of 0.234, and halfway through its shape is replaced by the empirical covariance.
  Convergence is checked with the effective sample size and $\hat R$.

## Reproducibility

- All randomness is seeded:
  - harmonic noise: seed 13
  - bump noise realisations: seeds 1000–1004
  - MCMC: seed 14, combined with the case, model and chain
- The bump results are identical for any number of MPI processes.
- Rerunning a case overwrites its files in `results/` and `figures/`.

## License

Released under the [MIT License](LICENSE).
