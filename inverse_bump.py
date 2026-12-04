"""Reconstruct a Gaussian bump on the harmonic trap with the GP and Thomas–Fermi models.

The trap is V(x) = x^2 / 2 + A exp(-(x - x0)^2 / (2 w^2)) and the unknowns are theta = (A, x0, w).
In the baseline and the width, noise and prior studies the true amplitude is A = mu_0 / 4, with
mu_0 the chemical potential of the unperturbed GP ground state. The interaction-strength study
keeps A = 0.3 and one prior for every g. The synthetic data come from the GP model on a mesh
four times finer than the inversion mesh, so the inversion does not commit an inverse crime.
The interval [-L, L] stands in for the real line. The run stops with an error if the true condensate
does not fit in it, and Gauss–Newton steps and MCMC proposals whose condensate does not fit are rejected.

For every case the script fits both models to NUM_REALISATIONS noise realisations (MAP and
Laplace), samples both posteriors with MCMC for the baseline only, and saves the numbers to
results/bump/<case>.npz. It then draws the figures of the case into figures/bump/<case>/ with
plot_bump.py. After a run of every case it also writes the tables and draws the study and
paper figures.

    python inverse_bump.py baseline                # run one case
    mpiexec -n 6 python inverse_bump.py baseline   # the same, shared over 6 processes, same results
    python inverse_bump.py                         # run every case, then the tables and study figures
"""

import sys
import zlib
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from mpi4py import MPI
from petsc4py import PETSc

from diagnostics import effective_sample_size, gelman_rubin
from forward import CondensateTooLarge, boundary_conditions, check_fits_domain, make_space, observe_density, solve_gpe


##########################################################   Experiment parameters  #########################################################

L = 15.0 # domain
PARAMETERS = ("A", "x0", "w")

# The data mesh is four times finer than the inversion mesh, which avoids the inverse crime.
# Both spacings should divide the interval length 2 * L.
H_INV = 0.01
H_DATA = H_INV / 4

NUM_PIXELS = 200
NUM_REALISATIONS = 5
SEED = 1000  # Realisation r adds sigma_e times the standard normal vector drawn with seed SEED + r, in every case.

# Converged when the full Gauss–Newton step is below GN_TOL posterior standard deviations. The GP objective
# is only accurate to about 5e-6, because the ground-state solve stops on an energy change of 1e-13, so the
# step's predicted decrease ||p||_H^2 / 2 cannot be resolved below ||p||_H = sqrt(2 * 5e-6) = 3e-3.
GN_TOL = 5e-3
GN_MAX_ITER = 200  # With a large model misfit Gauss–Newton converges only linearly, so TF can need many steps.
GN_MAX_HALVINGS = 30  # The line search fails when no damping alpha = 1, 1/2, ..., 2^-30 decreases the objective.
# MCMC runs for the representative realisation only: MCMC_CHAINS independent chains that keep
# MCMC_SAMPLES samples in total, each after MCMC_ADAPT discarded warm-up steps that tune its proposal.
MCMC_SAMPLES = 2000
MCMC_CHAINS = 4
MCMC_ADAPT = 500
TARGET_ACCEPTANCE = 0.234
MCMC_SEED = 14
LAPLACE_SAMPLES = 4000  # Draws from the Laplace approximation for its credible bands.

MODELS = ("GP", "TF")
RESULTS_DIR = Path(__file__).with_name("results") / "bump"


@dataclass(frozen=True)
class Case:
    """One experiment. delta scales the prior precision.

    A = None sets the true amplitude to mu_0 / 4 and scales the amplitude prior with mu_0.
    A fixed amplitude uses the fixed prior of the interaction-strength study.
    """
    name: str
    g: float = 62.742
    A: float | None = None
    x0: float = 1.0
    w: float = 0.4
    sigma: float = 0.3
    noise: float = 0.03
    delta: float = 1.0
    mcmc: bool = False


# The width, noise and prior studies change one setting of the baseline and include it.
# The interaction-strength study keeps the potential and the prior fixed for every g.
BASELINE = Case("baseline", mcmc=True)
STUDIES = {
    "g": [Case(f"g{g:g}", g=g, A=0.3) for g in (3.1371, 12.5484, 31.371, 62.742, 156.855, 313.71)],
    "w": [replace(BASELINE, name=f"w{w:g}", w=w, mcmc=False) for w in (0.1, 0.2, 0.8)],
    "noise": [replace(BASELINE, name=f"noise{100 * noise:g}", noise=noise, mcmc=False) for noise in (0.01, 0.10)],
    "delta": [replace(BASELINE, name=f"delta{delta:g}", delta=delta, mcmc=False) for delta in (0.25, 4.0)],
}
STUDIES_WITH_BASELINE = ("w", "noise", "delta")
CASES = {case.name: case for case in [BASELINE, *(case for cases in STUDIES.values() for case in cases)]}


def prior(mu0, case):
    """Return the prior mean and standard deviations of (A, x0, w), truncated to A > 0 and w > 0.

    With A = mu_0 / 4 the amplitude prior scales with mu_0: its mean is 0.75 and its std 0.5 times
    the true A. A fixed amplitude uses the same prior for every g. delta multiplies the prior
    precision, which divides the standard deviations by sqrt(delta).
    """
    if case.A is None:
        mean, std = np.array([3 * mu0 / 16, 0.8, 0.5]), np.array([mu0 / 8, 0.5, 0.3])
    else:
        mean, std = np.array([0.225, 0.8, 0.5]), np.array([0.15, 0.5, 0.3])
    return mean, std / np.sqrt(case.delta)


def bump(x, theta):
    """Return the perturbation V - V_0 = A exp(-(x - x0)^2 / (2 w^2)) at the points x."""
    A, x0, w = theta
    return A * np.exp(-(x - x0)**2 / (2 * w**2))


def bump_trap(x, theta):
    return 0.5 * x[0]**2 + bump(x[0], theta)


def bump_derivatives(x, theta):
    """Return the derivatives of the trap with respect to A, x0 and w, one per row."""
    A, x0, w = theta
    d = x[0] - x0
    G = np.exp(-d**2 / (2 * w**2))
    return np.array([G, A * G * d / w**2, A * G * d**2 / w**3])


def feasible(theta):
    """Return whether theta is admissible: a positive amplitude and width."""
    return theta[0] > 0 and theta[2] > 0


def strength(theta):
    """Return the integrated strength S = integral of V - V_0 = A w sqrt(2 pi)."""
    return theta[0] * theta[2] * np.sqrt(2 * np.pi)


def bump_inner(theta_a, theta_b):
    """Return the integral over the real line of the product of two bumps."""
    (A_a, x_a, w_a), (A_b, x_b, w_b) = theta_a, theta_b
    v = w_a**2 + w_b**2
    return A_a * A_b * np.sqrt(2 * np.pi) * w_a * w_b / np.sqrt(v) * np.exp(-(x_a - x_b)**2 / (2 * v))


def relative_l2_error(theta, theta_true):
    """Return ||bump(theta) - bump(theta_true)||_L2 / ||bump(theta_true)||_L2 in closed form."""
    squared = bump_inner(theta, theta) + bump_inner(theta_true, theta_true) - 2 * bump_inner(theta, theta_true)
    return np.sqrt(max(squared, 0.0) / bump_inner(theta_true, theta_true))


##########################################################   Generate synthetic data on the fine mesh  #########################################################

def nodal_profile(f):
    """Return the sorted node coordinates and the nodal values of a P1 function, gathered from all ranks."""
    V = f.function_space
    comm = V.mesh.comm
    num_owned = V.dofmap.index_map.size_local
    x = np.concatenate(comm.allgather(V.tabulate_dof_coordinates()[:num_owned, 0]))
    values = np.concatenate(comm.allgather(f.x.array[:num_owned]))
    order = np.argsort(x)
    return x[order], values[order]


def generate_data(case, comm=MPI.COMM_WORLD):
    """Solve the GP model on the fine data mesh. Return the truth, healing length and noise-free readings.

    The returned density rho_true and chemical potential mu_true are those of the true trap.
    response_max and response_rms measure how much the bump changes the noise-free readings,
    in noise standard deviations. The solves raise CondensateTooLarge if a condensate does not fit
    in the domain.
    """
    V_fine = make_space(-L, L, h=H_DATA, comm=comm)
    _, rho0, mu0 = solve_gpe(V_fine, lambda x: 0.5 * x[0]**2, g=case.g, tol=1e-13)
    # Local healing length of the unperturbed condensate at the bump position.
    xi0 = 1 / np.sqrt(2 * case.g * np.interp(case.x0, *nodal_profile(rho0)))

    theta_true = np.array([mu0 / 4 if case.A is None else case.A, case.x0, case.w])
    _, rho, mu_true = solve_gpe(V_fine, lambda x: bump_trap(x, theta_true), g=case.g, tol=1e-13)
    X, clean, _ = observe_density(rho, h=H_DATA, sigma=case.sigma, m=NUM_PIXELS, sigma_e=0.0)
    _, clean0, _ = observe_density(rho0, h=H_DATA, sigma=case.sigma, m=NUM_PIXELS, sigma_e=0.0)
    x_data, rho_true = nodal_profile(rho)

    # The noise standard deviation is relative to the highest noise-free reading.
    sigma_e = case.noise * clean.max()
    response = (clean - clean0) / sigma_e
    return dict(mu0=mu0, xi0=xi0, theta_true=theta_true, X=X, clean=clean, sigma_e=sigma_e,
                x_data=x_data, rho_true=rho_true, mu_true=mu_true,
                response_max=np.abs(response).max(), response_rms=np.sqrt(np.mean(response**2)))


def standard_noise(r):
    """Return the standard normal vector of realisation r, drawn with seed SEED + r. Every case reuses them."""
    return np.random.default_rng(SEED + r).standard_normal(NUM_PIXELS)


##########################################################   Forward models and their Jacobians  #########################################################

def clean_pixels(rho, case):
    """Return the predicted observed density on the pixel centres, without noise."""
    _, prediction, _ = observe_density(rho, h=H_INV, sigma=case.sigma, m=NUM_PIXELS, sigma_e=0.0)
    return prediction


def gpe_tangents(V, case, theta, u, mu):
    """Compute the nodal ground-state derivatives with respect to A, x0 and w, one per row."""
    # Differentiate the stationary GPE residual using the interpolated trap, as the solver does.
    potential = fem.Function(V)
    potential.interpolate(lambda x: bump_trap(x, theta))
    mu = fem.Constant(V.mesh, float(mu))  # A Constant avoids a new form compilation per mu.
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    F = (
        0.5 * ufl.inner(ufl.grad(u), ufl.grad(v))
        + (potential + case.g * u**2 - mu) * u * v
    ) * ufl.dx
    _, bc = boundary_conditions(V)
    A = assemble_matrix(fem.form(ufl.derivative(F, u, du)), bcs=[bc])
    A.assemble()

    # One forcing vector per parameter. Only the forcing differs between the three solves.
    dpotential = fem.Function(V)
    forcing_form = fem.form(-dpotential * u * v * ufl.dx)
    forcings = []
    for i in range(len(PARAMETERS)):
        dpotential.interpolate(lambda x, i=i: bump_derivatives(x, theta)[i])
        forcings.append(assemble_vector(forcing_form))
    coupling = assemble_vector(fem.form(-u * v * ufl.dx))
    for vector in (*forcings, coupling):
        vector.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bc.set(vector.array_w)

    # The last rank owns mu_theta, so the state DOFs keep their original numbering.
    comm = V.mesh.comm
    start, end = A.getOwnershipRange()
    n_owned = end - start
    n_global = A.getSize()[0]
    owns_mu = int(comm.rank == comm.size - 1)
    column = PETSc.Mat().createAIJ(
        size=((n_owned, n_global), (owns_mu, 1)), nnz=(owns_mu, 1 - owns_mu), comm=comm
    )
    column.setValues(np.arange(start, end, dtype=PETSc.IntType), [0], coupling.array_r)
    column.assemble()
    row = column.transpose(PETSc.Mat())

    # Solve [A, column; column.T, 0] [u_theta; mu_theta] = [forcing; 0] for each parameter.
    # The last row enforces integral(u * u_theta) = 0.
    system = PETSc.Mat().createNest([[A, column], [row, None]], comm=comm)
    system.assemble()
    system.convert(PETSc.Mat.Type.AIJ)
    solution, rhs = system.createVecs()

    solver = PETSc.KSP().create(comm)
    try:
        solver.setOptionsPrefix("bump_sensitivity_")
        solver.setOperators(system)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.pc.setType(PETSc.PC.Type.LU)
        solver.pc.setFactorSolverType("mumps")
        solver.setFromOptions()
        solver.setErrorIfNotConverged(True)

        # The LU factorisation from the first solve is reused for the other two.
        tangent = fem.Function(V)
        tangents = np.empty((len(PARAMETERS), tangent.x.array.size))
        for i, forcing in enumerate(forcings):
            rhs.set(0.0)
            rhs.array_w[:n_owned] = forcing.array_r
            solver.solve(rhs, solution)
            tangent.x.array[:n_owned] = solution.array_r[:n_owned]
            tangent.x.scatter_forward()
            tangents[i] = tangent.x.array
        return tangents
    finally:
        for obj in (solver, solution, rhs, system, row, column, coupling, *forcings, A):
            obj.destroy()


def gpe_pixel_jacobian(V, case, u, tangents):
    """Return the pixel Jacobian with one column per parameter."""
    drho = fem.Function(V)
    columns = []
    for tangent in tangents:
        drho.x.array[:] = 2 * u.x.array * tangent
        columns.append(clean_pixels(drho, case))
    return np.column_stack(columns)


class GPModel:
    """GP forward map on the inversion mesh.

    Every solve starts from the same initial guess, the default of solve_gpe, so the prediction
    depends on theta only and not on which solves came before.
    """

    def __init__(self, V, case):
        self.V, self.case = V, case

    def __call__(self, theta, with_jacobian=False):
        u, rho, mu = solve_gpe(self.V, lambda x: bump_trap(x, theta), g=self.case.g, tol=1e-13)
        prediction = clean_pixels(rho, self.case)
        if not with_jacobian:
            return prediction, None
        tangents = gpe_tangents(self.V, self.case, theta, u, mu)
        return prediction, gpe_pixel_jacobian(self.V, self.case, u, tangents)


def tf_chemical_potential(potential, comm, g):
    """Return mu such that the nodal TF density max(mu - V, 0) / g has unit mass."""
    # The mass is piecewise linear in mu. With the k lowest nodes occupied it equals
    # H_INV / g * (k mu - sum of their potentials), so each k gives one candidate mu.
    values = np.sort(np.concatenate(comm.allgather(potential)))
    k = np.arange(1, values.size + 1)
    candidates = (g / H_INV + np.cumsum(values)) / k
    # The right candidate lies between the k-th and (k+1)-th lowest potentials.
    upper = np.append(values[1:], np.inf)
    return candidates[np.flatnonzero((values <= candidates) & (candidates <= upper))[0]]


def tf_ground_state(V, case, theta):
    """Return the nodal TF density max(mu - V, 0) / g with unit mass and its chemical potential mu.

    Raise CondensateTooLarge if the TF cloud does not fit in the domain.
    """
    num_owned = V.dofmap.index_map.size_local
    potential = bump_trap(V.tabulate_dof_coordinates().T, theta)
    mu = tf_chemical_potential(potential[:num_owned], V.mesh.comm, case.g)

    # The cloud may split in two when the bump rises above mu, so no single interval is assumed.
    rho = fem.Function(V)
    rho.x.array[:] = np.maximum(mu - potential, 0.0) / case.g
    check_fits_domain(rho)
    return rho, mu


def tf_prediction(V, case, theta, with_jacobian=False):
    """Predict the observations from the TF density max(mu - V, 0) / g with unit mass."""
    comm = V.mesh.comm
    num_owned = V.dofmap.index_map.size_local
    rho, _ = tf_ground_state(V, case, theta)
    prediction = clean_pixels(rho, case)
    if not with_jacobian:
        return prediction, None

    # Keeping unit mass makes mu_theta the mean of dV/dtheta over the occupied nodes.
    occupied = rho.x.array > 0
    dpotential = bump_derivatives(V.tabulate_dof_coordinates().T, theta)
    count = comm.allreduce(np.count_nonzero(occupied[:num_owned]))
    mu_theta = comm.allreduce(dpotential[:, :num_owned][:, occupied[:num_owned]].sum(axis=1)) / count

    drho = fem.Function(V)
    columns = []
    for dmu, dV in zip(mu_theta, dpotential):
        drho.x.array[:] = np.where(occupied, (dmu - dV) / case.g, 0.0)
        columns.append(clean_pixels(drho, case))
    return prediction, np.column_stack(columns)


##########################################################   MAP inversion  #########################################################

@dataclass
class Problem:
    """Noisy readings and prior of one inversion. The objective is the negative log posterior up to a constant."""
    y: np.ndarray
    sigma_e: float
    prior_mean: np.ndarray
    prior_std: np.ndarray

    def objective(self, theta, prediction):
        if not feasible(theta):
            return np.inf
        residual = (prediction - self.y) / self.sigma_e
        return 0.5 * (residual @ residual) + 0.5 * np.sum(((theta - self.prior_mean) / self.prior_std)**2)

    def trial_objective(self, predict, theta):
        """Return the objective at a trial theta, or inf when theta is inadmissible.

        theta is inadmissible when A or w is not positive, or when its condensate does not fit in the domain.
        """
        if not feasible(theta):
            return np.inf
        try:
            return self.objective(theta, predict(theta)[0])
        except CondensateTooLarge:
            return np.inf

    def gradient(self, theta, prediction, jacobian):
        return jacobian.T @ (prediction - self.y) / self.sigma_e**2 + (theta - self.prior_mean) / self.prior_std**2

    def curvature(self, jacobian):
        """Return the Gauss–Newton Hessian. Its inverse at the MAP estimate is the Laplace covariance."""
        J = jacobian / self.sigma_e
        return J.T @ J + np.diag(1 / self.prior_std**2)


def gauss_newton(predict, problem, max_iter=GN_MAX_ITER):
    """Damped Gauss–Newton from the prior mean.

    Each iteration solves H step = -gradient. Convergence is tested on the full, undamped step:
    the status is "converged" when sqrt(step^T H step) <= GN_TOL, i.e. the step is below GN_TOL
    posterior standard deviations. Otherwise alpha is halved from 1 until theta + alpha step is
    admissible (A > 0, w > 0 and a condensate that fits in the domain) and lowers the objective.
    If no alpha down to 2^-GN_MAX_HALVINGS does, the status is "line search failed", not converged.

    Return the last iterate with the prediction and Jacobian there, the objective, the number of
    accepted steps, the status and the history: per iteration the objective, the curvature-weighted
    norm sqrt(step^T H step) of the full step and the accepted alpha (None on the final iteration).
    """
    theta = problem.prior_mean.copy()
    history = []
    for iteration in range(max_iter):
        prediction, jacobian = predict(theta, with_jacobian=True)
        cost = problem.objective(theta, prediction)
        hessian = problem.curvature(jacobian)
        step = -np.linalg.solve(hessian, problem.gradient(theta, prediction, jacobian))
        step_norm = np.sqrt(step @ hessian @ step)

        alpha = None
        if step_norm > GN_TOL:
            for damping in 0.5**np.arange(GN_MAX_HALVINGS + 1):
                trial = theta + damping * step
                if problem.trial_objective(predict, trial) < cost:
                    alpha = damping
                    break
        history.append((cost, step_norm, alpha))
        if alpha is None:
            return dict(theta=theta, prediction=prediction, jacobian=jacobian, cost=cost, iterations=iteration,
                        status="converged" if step_norm <= GN_TOL else "line search failed", history=history)
        theta = trial
    raise RuntimeError(f"Gauss–Newton did not converge in {max_iter} iterations.")


def failed_record(status, seconds):
    """Return the record of a reconstruction that raised an error, so that it is counted, not discarded."""
    n = len(PARAMETERS)
    return dict(theta_map=np.full(n, np.nan), cov=np.full((n, n), np.nan), std=np.full(n, np.nan),
                corr=np.full((n, n), np.nan), interval=np.full((n, 2), np.nan), inside=np.zeros(n, bool),
                S_map=np.nan, rel_A=np.nan, dx0=np.nan, rel_w=np.nan, rel_S=np.nan, rel_L2=np.nan, chi2=np.nan,
                iterations=-1, step_norm=np.nan, status=status, seconds=seconds,
                prediction=np.full(NUM_PIXELS, np.nan), history=np.empty((0, 3)))


def reconstruct(predict, problem, theta_true):
    """Fit one model to one realisation. Return the MAP estimate, Laplace covariance and error measures.

    chi2 is the normalised data misfit ||(G(theta_MAP) - y) / sigma_e||^2 / m, close to 1 for a correct model.
    step_norm is the norm of the last full Gauss–Newton step, and history has one row
    (objective, step norm, alpha) per iteration, with alpha = nan on the final one.
    """
    start = perf_counter()
    try:
        fit = gauss_newton(predict, problem)
        cov = np.linalg.inv(problem.curvature(fit["jacobian"]))
    except (RuntimeError, PETSc.Error, np.linalg.LinAlgError) as error:
        return failed_record(f"error: {error}", perf_counter() - start)
    seconds = perf_counter() - start

    theta, std = fit["theta"], np.sqrt(np.diag(cov))
    interval = theta[:, None] + 1.96 * std[:, None] * np.array([-1.0, 1.0])
    residual = (fit["prediction"] - problem.y) / problem.sigma_e
    return dict(
        theta_map=theta, cov=cov, std=std, corr=cov / np.outer(std, std), interval=interval,
        inside=(interval[:, 0] <= theta_true) & (theta_true <= interval[:, 1]), S_map=strength(theta),
        rel_A=theta[0] / theta_true[0] - 1, dx0=theta[1] - theta_true[1], rel_w=theta[2] / theta_true[2] - 1,
        rel_S=strength(theta) / strength(theta_true) - 1, rel_L2=relative_l2_error(theta, theta_true),
        chi2=residual @ residual / NUM_PIXELS, iterations=fit["iterations"], step_norm=fit["history"][-1][1],
        status=fit["status"], seconds=seconds, prediction=fit["prediction"],
        history=np.array([(cost, norm, np.nan if alpha is None else alpha) for cost, norm, alpha in fit["history"]]),
    )


##########################################################   MCMC and credible bands  #########################################################

def random_walk_metropolis(objective, theta_start, proposal_cov, num_samples, seed, num_adapt=0):
    """Sample the truncated posterior with Gaussian proposals, including repeated states.

    Proposals outside the admissible set, or with an infinite objective because their condensate
    does not fit in the domain, are always rejected.

    The first num_adapt steps tune the proposal and are discarded. Their first half scales the
    given proposal towards TARGET_ACCEPTANCE with a Robbins–Monro update. The second half replaces
    its shape by 2.38^2 / d times the covariance of the warm-up samples and tunes the scale again.
    The kept samples use the final proposal unchanged, so they form a valid Metropolis chain.
    Return the kept samples and their acceptance rate.
    """
    rng = np.random.default_rng(seed)
    d = len(theta_start)
    theta = np.array(theta_start, dtype=float)
    cost = objective(theta)

    def step(factor):
        """Make one Metropolis step. Return whether it moved and the acceptance probability of the proposal."""
        nonlocal theta, cost
        proposal = theta + factor @ rng.normal(size=d)
        if not feasible(proposal):
            return False, 0.0
        trial_cost = objective(proposal)
        probability = np.exp(min(0.0, cost - trial_cost)) if np.isfinite(trial_cost) else 0.0
        # Compare log(u) to the log posterior ratio for numerical stability.
        if np.log(rng.random()) <= cost - trial_cost:
            theta, cost = proposal, trial_cost
            return True, probability
        return False, probability

    shape, log_scale, half = np.array(proposal_cov, dtype=float), 0.0, num_adapt // 2
    warmup = np.empty((num_adapt, d))
    for k in range(num_adapt):
        if k == half:
            # The small multiple of the given proposal keeps the shape positive definite.
            shape = 2.38**2 / d * np.cov(warmup[:k].T) + 1e-6 * np.diag(np.diag(proposal_cov))
            log_scale = 0.0
        _, probability = step(np.linalg.cholesky(np.exp(log_scale) * shape))
        warmup[k] = theta
        log_scale += (probability - TARGET_ACCEPTANCE) / np.sqrt(k % max(half, 1) + 1)

    factor = np.linalg.cholesky(np.exp(log_scale) * shape)
    samples = np.empty((num_samples, d))
    accepted = 0
    for k in range(num_samples):
        accepted += step(factor)[0]
        samples[k] = theta
    return samples, accepted / num_samples


def sample_posterior(predict, problem, theta_map, cov, seed, num_samples):
    """Run one random-walk Metropolis chain from the MAP estimate. Return the chain, acceptance rate and wall time."""
    # The chain starts at the MAP estimate with 2.38^2 / d times the Laplace covariance as proposal,
    # which the warm-up then adapts to the actual posterior.
    start = perf_counter()
    chain, acceptance = random_walk_metropolis(
        partial(problem.trial_objective, predict),
        theta_map, 2.38**2 / len(PARAMETERS) * cov, num_samples, seed, num_adapt=MCMC_ADAPT,
    )
    return chain, acceptance, perf_counter() - start


def credible_band(x, samples):
    """Return the pointwise 2.5% and 97.5% quantiles of V - V_0 over parameter samples."""
    profiles = samples[:, :1] * np.exp(-(x - samples[:, 1:2])**2 / (2 * samples[:, 2:3]**2))
    return np.quantile(profiles, [0.025, 0.975], axis=0)


##########################################################   Run one case  #########################################################

def run_case(case):
    """Fit both models to every noise realisation of one case, then save its results and figures.

    Under mpiexec the processes share the work: each owns a full copy of the meshes and takes
    every size-th noise realisation, then one MCMC chain at a time. Every task has its own seed,
    so the results do not depend on the number of processes.
    """
    world = MPI.COMM_WORLD
    rank, size = world.rank, world.size
    start = perf_counter()
    truth = generate_data(case, comm=MPI.COMM_SELF)
    theta_true, clean, sigma_e = truth["theta_true"], truth["clean"], truth["sigma_e"]
    prior_mean, prior_std = prior(truth["mu0"], case)
    V = make_space(-L, L, h=H_INV, comm=MPI.COMM_SELF)
    gp = GPModel(V, case)
    predictors = {"GP": gp, "TF": partial(tf_prediction, V, case)}

    # Difference between the inversion and data discretisations at the truth, in noise standard deviations.
    gap = (gp(theta_true)[0] - clean) / sigma_e
    results = dict(name=case.name, g=case.g, x0=case.x0, w=case.w, sigma=case.sigma, noise=case.noise,
                   delta=case.delta, **truth, prior_mean=prior_mean, prior_std=prior_std,
                   gap_max=np.abs(gap).max(), gap_rms=np.sqrt(np.mean(gap**2)), processes=size,
                   seeds=SEED + np.arange(NUM_REALISATIONS), mcmc=case.mcmc)

    local = {}
    for r in range(rank, NUM_REALISATIONS, size):
        problem = Problem(clean + sigma_e * standard_noise(r), sigma_e, prior_mean, prior_std)
        local[r] = {model: reconstruct(predict, problem, theta_true) for model, predict in predictors.items()}
        print(f"{case.name} realisation {r:2d} (process {rank}): " + ", ".join(
            f"{model} {local[r][model]['status']} after {local[r][model]['iterations']} steps "
            f"({local[r][model]['seconds']:.1f} s)" for model in MODELS), flush=True)
    fits = {r: fit for part in world.allgather(local) for r, fit in part.items()}
    records = {model: [fits[r][model] for r in range(NUM_REALISATIONS)] for model in MODELS}

    # The histories differ in length, so only the one of the representative realisation is kept.
    histories = {model: [record.pop("history") for record in records[model]] for model in MODELS}
    for model in MODELS:
        for key in records[model][0]:
            results[f"{model}_{key}"] = np.array([record[key] for record in records[model]])

    # The figures and the MCMC use the first realisation where both models converged.
    converged = np.logical_and.reduce([results[f"{model}_status"] == "converged" for model in MODELS])
    representative = int(np.argmax(converged))
    for model in MODELS:
        results[f"{model}_history"] = histories[model][representative]
    y = clean + sigma_e * standard_noise(representative)
    problem = Problem(y, sigma_e, prior_mean, prior_std)
    case_seed = zlib.crc32(case.name.encode())
    tasks = [(model, chain) for model in MODELS for chain in range(MCMC_CHAINS)] if case.mcmc else []
    local = {}
    for model, chain in tasks[rank::size]:
        index = MODELS.index(model)
        print(f"{case.name}: {model} MCMC chain {chain} (process {rank})", flush=True)
        local[model, chain] = sample_posterior(
            predictors[model], problem, results[f"{model}_theta_map"][representative],
            results[f"{model}_cov"][representative], [MCMC_SEED, index, case_seed, chain], MCMC_SAMPLES // MCMC_CHAINS)
    chains = world.gather(local, root=0)
    if rank != 0:
        return None
    chains = {task: value for part in chains for task, value in part.items()}

    x = np.linspace(case.x0 - max(3.0, 5 * case.w), case.x0 + max(3.0, 5 * case.w), 601)
    results.update(representative=representative, y_rep=y, x_band=x)
    for index, model in enumerate(MODELS):
        theta_map = results[f"{model}_theta_map"][representative]
        cov = results[f"{model}_cov"][representative]
        # Laplace samples outside the admissible set A > 0, w > 0 are discarded, which truncates
        # the Gaussian as the prior does.
        draws = np.random.default_rng([MCMC_SEED, index, case_seed, MCMC_CHAINS]).multivariate_normal(
            theta_map, cov, LAPLACE_SAMPLES)
        admissible = (draws[:, 0] > 0) & (draws[:, 2] > 0)
        results.update({f"{model}_band_laplace": credible_band(x, draws[admissible]),
                        f"{model}_laplace_rejected": 1 - admissible.mean()})
        if not case.mcmc:
            continue
        samples = np.array([chains[model, chain][0] for chain in range(MCMC_CHAINS)])
        results.update({
            f"{model}_chain": samples,
            f"{model}_acceptance": np.array([chains[model, chain][1] for chain in range(MCMC_CHAINS)]),
            f"{model}_mcmc_seconds": np.array([chains[model, chain][2] for chain in range(MCMC_CHAINS)]),
            # The ESS of the pooled samples is the sum of the ESS of the independent chains.
            f"{model}_ess": np.array([sum(effective_sample_size(s[:, j]) for s in samples)
                                      for j in range(len(PARAMETERS))]),
            f"{model}_rhat": gelman_rubin(samples),
            f"{model}_band_mcmc": credible_band(x, samples.reshape(-1, len(PARAMETERS))),
        })

    # Densities and chemical potentials at the MAP estimates, and the TF density of the true trap.
    _, rho, mu = solve_gpe(V, lambda x: bump_trap(x, results["GP_theta_map"][representative]), g=case.g, tol=1e-13)
    tf_map, tf_mu_map = tf_ground_state(V, case, results["TF_theta_map"][representative])
    tf_true, tf_mu_true = tf_ground_state(V, case, theta_true)
    results.update(x_inv=nodal_profile(rho)[0], GP_rho_map=nodal_profile(rho)[1], GP_mu_map=mu,
                   TF_rho_map=nodal_profile(tf_map)[1], TF_mu_map=tf_mu_map,
                   TF_rho_true=nodal_profile(tf_true)[1], TF_mu_true=tf_mu_true)
    results["seconds"] = perf_counter() - start

    if rank == 0:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{case.name}.npz"
        np.savez(path, **results)
        print(f"Saved {path}")
        print_case(results)
        from plot_bump import plot_case  # Imported here because plot_bump imports this module.
        plot_case(results)
    return results


##########################################################   Statistics and printout  #########################################################

def statistics(results, model):
    """Return the statistics of one model over its converged realisations.

    bias_over_std is the absolute bias divided by the mean Laplace standard deviation, and
    corr_A_w is the Laplace correlation of A and w, averaged over the realisations.
    """
    ok = results[f"{model}_status"] == "converged"
    theta = results[f"{model}_theta_map"][ok]
    error = theta - results["theta_true"]
    stats = dict(
        successes=int(ok.sum()), failures=int((~ok).sum()),
        mean=theta.mean(axis=0), bias=error.mean(axis=0), std=theta.std(axis=0, ddof=1),
        rmse=np.sqrt((error**2).mean(axis=0)), laplace_std=results[f"{model}_std"][ok].mean(axis=0),
        coverage=results[f"{model}_inside"][ok].mean(axis=0), chi2=results[f"{model}_chi2"][ok].mean(),
    )
    stats["bias_over_std"] = np.abs(stats["bias"]) / stats["laplace_std"]
    for key, values in (("rel_A", results[f"{model}_rel_A"][ok]), ("rel_w", results[f"{model}_rel_w"][ok]),
                        ("rel_S", results[f"{model}_rel_S"][ok]), ("rel_L2", results[f"{model}_rel_L2"][ok]),
                        ("corr_A_w", results[f"{model}_corr"][ok][:, 0, 2])):
        stats[f"{key}_mean"], stats[f"{key}_std"] = values.mean(), values.std(ddof=1)
    return stats


def numbers(values, digits=5):
    return ", ".join(f"{value:.{digits}g}" for value in values)


def print_case(results):
    """Print the setup, the representative realisation and the statistics over all realisations."""
    theta_true = results["theta_true"]
    rep = int(results["representative"])
    w_over_xi0 = float(results["w"]) / float(results["xi0"])
    print(f"\n{str(results['name'])}: g={float(results['g']):g}, x0={float(results['x0']):g}, "
          f"w={float(results['w']):g}, sigma={float(results['sigma']):g}, noise={float(results['noise']):.0%}, "
          f"delta={float(results['delta']):g}")
    print(f"mu0={float(results['mu0']):.6f}, true (A, x0, w)=({numbers(theta_true, 6)}), "
          f"S={strength(theta_true):.6f}, xi0={float(results['xi0']):.6f}, w/xi0={w_over_xi0:.4f}")
    print(f"Prior mean ({numbers(results['prior_mean'])}), prior std ({numbers(results['prior_std'])}), "
          f"truncated to A > 0 and w > 0")
    print(f"Data mesh h={H_DATA:g}, inversion mesh h={H_INV:g}, {NUM_PIXELS} pixels, "
          f"sigma_e={float(results['sigma_e']):.4e}, noise seeds {numbers(results['seeds'])}")
    print(f"Density response to the bump (readings with minus without the bump): "
          f"max {float(results['response_max']):.2f}, rms {float(results['response_rms']):.2f} noise standard deviations")
    print(f"Discretisation gap at the truth (GP on the inversion mesh minus the data): "
          f"max {float(results['gap_max']):.2e}, rms {float(results['gap_rms']):.2e} noise standard deviations")

    mcmc = bool(results["mcmc"])
    chains = {model: results[f"{model}_chain"] for model in MODELS} if mcmc else {}
    if mcmc:
        num_chains, per_chain = chains["GP"].shape[:2]
        sampling = f", and MCMC with {num_chains} chains of {per_chain} samples after {MCMC_ADAPT} warm-up steps each"
    print(f"\nRealisation {rep}: MAP with Laplace std and 95% interval" + (sampling if mcmc else ""))
    print(f"{'Model':<6}{'Param':<6}{'True':>10}{'MAP':>10}{'Laplace std':>13}{'95% interval':>24}{'Inside':>8}"
          + (f"{'MCMC mean':>11}{'MCMC std':>10}{'ESS':>7}{'R-hat':>8}" if mcmc else ""))
    for model in MODELS:
        for j, name in enumerate(PARAMETERS):
            low, high = results[f"{model}_interval"][rep, j]
            inside = "yes" if results[f"{model}_inside"][rep, j] else "no"
            line = (f"{model if j == 0 else '':<6}{name:<6}{theta_true[j]:10.5f}{results[f'{model}_theta_map'][rep, j]:10.5f}"
                    f"{results[f'{model}_std'][rep, j]:13.5f}{f'[{low:.5f}, {high:.5f}]':>24}{inside:>8}")
            if mcmc:
                pooled = chains[model].reshape(-1, len(PARAMETERS))
                line += (f"{pooled[:, j].mean():11.5f}{pooled[:, j].std(ddof=1):10.5f}"
                         f"{results[f'{model}_ess'][j]:7.0f}{results[f'{model}_rhat'][j]:8.3f}")
            print(line)
    print(f"{'Model':<6}{'chi2':>8}{'GN steps':>10}{'Final step':>12}{'Status':>20}{'Laplace inadmissible':>22}"
          + (f"{'Accept':>8}{'MCMC time per chain':>21}" if mcmc else ""))
    for model in MODELS:
        print(f"{model:<6}{results[f'{model}_chi2'][rep]:8.4f}{results[f'{model}_iterations'][rep]:10d}"
              f"{results[f'{model}_step_norm'][rep]:12.2e}{results[f'{model}_status'][rep]:>20}"
              f"{float(results[f'{model}_laplace_rejected']):22.2%}"
              + (f"{results[f'{model}_acceptance'].mean():8.1%}{results[f'{model}_mcmc_seconds'].mean():20.0f}s"
                 if mcmc else ""))

    print(f"\nChemical potentials: GP with the true trap {float(results['mu_true']):.6f} (data mesh), "
          f"GP at its MAP {float(results['GP_mu_map']):.6f}, TF at its MAP {float(results['TF_mu_map']):.6f}, "
          f"TF with the true trap {float(results['TF_mu_true']):.6f}")

    print(f"\nGauss–Newton iterations for realisation {rep} (step norm in the curvature, i.e. posterior std units)")
    print(f"{'Model':<6}{'Iter':>5}{'Objective':>14}{'Step norm':>12}{'alpha':>8}")
    for model in MODELS:
        for k, (objective, step_norm, alpha) in enumerate(results[f"{model}_history"]):
            damping = f"{alpha:8g}" if np.isfinite(alpha) else f"{'stop':>8}"
            print(f"{model if k == 0 else '':<6}{k:5d}{objective:14.4f}{step_norm:12.3e}{damping}")
    print()
    pairs = ((0, 1), (0, 2), (1, 2))
    print(f"{'Correlation (Laplace/MCMC)' if mcmc else 'Laplace correlation':<28}"
          + "".join(f"{PARAMETERS[i] + '-' + PARAMETERS[j]:>16}" for i, j in pairs))
    for model in MODELS:
        laplace = results[f"{model}_corr"][rep]
        if mcmc:
            sampled = np.corrcoef(chains[model].reshape(-1, len(PARAMETERS)).T)
            print(f"{model:<28}" + "".join(f"{f'{laplace[i, j]:+.3f}/{sampled[i, j]:+.3f}':>16}" for i, j in pairs))
        else:
            print(f"{model:<28}" + "".join(f"{laplace[i, j]:+16.3f}" for i, j in pairs))

    print(f"\nOver {NUM_REALISATIONS} noise realisations (statistics over the converged runs)")
    print(f"{'Model':<6}{'Param':<6}{'Mean MAP':>11}{'Bias':>11}{'Emp. std':>11}{'RMSE':>11}"
          f"{'Laplace std':>13}{'Coverage':>10}")
    for model in MODELS:
        stats = statistics(results, model)
        for j, name in enumerate(PARAMETERS):
            print(f"{model if j == 0 else '':<6}{name:<6}{stats['mean'][j]:11.5f}{stats['bias'][j]:+11.5f}"
                  f"{stats['std'][j]:11.5f}{stats['rmse'][j]:11.5f}{stats['laplace_std'][j]:13.5f}"
                  f"{stats['coverage'][j]:10.0%}")
    print(f"{'Model':<6}{'Rel. bias A':>18}{'Rel. bias w':>18}{'Rel. bias S':>18}{'Rel. L2':>10}"
          f"{'Mean chi2':>11}{'Failed':>8}{'Time/run':>10}")
    for model in MODELS:
        stats = statistics(results, model)
        bias = "".join(f"{f'{stats[f"{key}_mean"]:+.4f}±{stats[f"{key}_std"]:.4f}':>18}"
                       for key in ("rel_A", "rel_w", "rel_S"))
        print(f"{model:<6}{bias}{stats['rel_L2_mean']:10.4f}{stats['chi2']:11.4f}{stats['failures']:8d}"
              f"{results[f'{model}_seconds'].mean():9.2f}s")
    for model in MODELS:
        status = results[f"{model}_status"]
        for r in np.flatnonzero(status != "converged"):
            print(f"{model} realisation {r} not converged: {status[r]}, final step norm "
                  f"{results[f'{model}_step_norm'][r]:.2e} after {results[f'{model}_iterations'][r]} steps")
    print(f"Total wall time {float(results['seconds']):.0f} s with {int(results['processes'])} process(es)", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        run_case(CASES[name])
    if not sys.argv[1:] and MPI.COMM_WORLD.rank == 0:
        from plot_bump import plot_paper, plot_summary
        plot_summary()
        plot_paper()
