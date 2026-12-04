"""Recover the frequency of a harmonic trap with the GPE and Thomas–Fermi models.

The trap is V(x) = omega^2 x^2 / 2 and the only unknown is omega. The synthetic data come from
the same mesh and GPE forward model as the inversion (an inverse crime, on purpose), so the
experiment checks the inversion machinery: the sensitivity Jacobian against finite differences,
the Gauss–Newton MAP estimate, the Laplace approximation and random-walk Metropolis.

The interval [-L, L] stands in for the real line. The run stops with an error if the true condensate
does not fit in it, and Gauss–Newton steps and MCMC proposals whose condensate does not fit are rejected.

The script prints a summary, saves the numbers to results/harmonic/<case>.npz and draws the
figures into figures/harmonic/<case>/ with plot_harmonic.py.

    python inverse_harmonic.py            # run every case (the baseline)
    python inverse_harmonic.py baseline   # run one case
"""

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from petsc4py import PETSc

from diagnostics import effective_sample_size
from forward import (CondensateTooLarge, boundary_conditions, check_fits_domain, energy, make_space,
                     observe_density, solve_gpe)
from plot_harmonic import plot_case


##########################################################   Experiment parameters  #########################################################

L = 15.0 # The inversion mesh  [-L, L] 
OMEGA_TRUE = 1.1 # true trap frequency for the synthetic data

# The mesh spacing should divide the interval length 2 * L. Data and inversion share this mesh.
H = 0.01

NUM_PIXELS = 200
SEED = 13

OMEGA_PRIOR_MEAN = 1.0
OMEGA_PRIOR_STD = 0.2
GN_TOL = 1e-3  # Converged when the full Gauss–Newton step is below this many posterior standard deviations.
GN_MAX_HALVINGS = 30  # The line search fails when no damping alpha = 1, 1/2, ..., 2^-30 decreases the objective.
MCMC_SAMPLES = 1000
MCMC_SEED = 14
FD_STEP = 1e-5  # Perturbation t of the central-difference Jacobian check.

MODELS = ("GPE", "TF")
RESULTS_DIR = Path(__file__).with_name("results") / "harmonic"


@dataclass(frozen=True)
class Case:
    """Interaction strength g, blur width sigma and noise level relative to the peak reading."""
    name: str
    g: float = 62.742
    sigma: float = 0.3
    noise: float = 0.03


# Further cases can be added here, e.g. Case("noise10", noise=0.10).
CASES = {case.name: case for case in [Case("baseline")]}


def harmonic_trap(x, omega):
    return 0.5 * omega**2 * x[0]**2


##########################################################   Generate synthetic data on the inversion mesh  #########################################################

def generate_data(V, case):
    """Return the pixel centres, the clean and noisy readings, and the noise standard deviation."""
    # Inverse crime: the clean readings are the GPE prediction of the inversion at the true omega.
    # The solve raises CondensateTooLarge if the true condensate does not fit in the domain.
    _, rho, _ = harmonic_gpe(V, case, OMEGA_TRUE)
    X, clean, _ = observe_density(rho, h=H, sigma=case.sigma, m=NUM_PIXELS, sigma_e=0.0)

    # Set the noise standard deviation from the pixel with highest measured density
    sigma_e = case.noise * clean.max()
    y = clean + np.random.default_rng(SEED).normal(0.0, sigma_e, NUM_PIXELS)
    return X, clean, y, sigma_e


##########################################################   Forward models and their Jacobians  #########################################################

def prior_penalty(omega):
    """Return the negative log of the positive-frequency Gaussian prior up to a constant."""
    if omega <= 0:
        return np.inf
    return 0.5 * ((omega - OMEGA_PRIOR_MEAN) / OMEGA_PRIOR_STD)**2


def clean_pixels(rho, case):
    """Return the predicted observed density on the pixel centres, without noise."""
    _, prediction, _ = observe_density(rho, h=H, sigma=case.sigma, m=NUM_PIXELS, sigma_e=0.0)
    return prediction


def harmonic_gpe(V, case, omega):
    """Return the normalised ground state, its density and chemical potential for a given trapping potential."""
    return solve_gpe(V, lambda x: harmonic_trap(x, omega), g=case.g, tol=1e-13)


def gpe_tangent(V, case, omega, u, mu):
    """Compute the nodal ground-state derivative with a coupled block solve."""
    # Differentiate the stationary GPE residual using the interpolated trap, as the solver does.
    potential = fem.Function(V)
    potential.interpolate(lambda x: harmonic_trap(x, omega))
    dpotential = fem.Function(V)
    dpotential.interpolate(lambda x: omega * x[0]**2)
    mu = fem.Constant(V.mesh, float(mu))  # A Constant avoids a new form compilation per mu.
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    F = (
        0.5 * ufl.inner(ufl.grad(u), ufl.grad(v))
        + (potential + case.g * u**2 - mu) * u * v
    ) * ufl.dx
    _, bc = boundary_conditions(V)
    A = assemble_matrix(fem.form(ufl.derivative(F, u, du)), bcs=[bc])
    A.assemble()
    forcing = assemble_vector(fem.form(-dpotential * u * v * ufl.dx))
    coupling = assemble_vector(fem.form(-u * v * ufl.dx))
    for vector in (forcing, coupling):
        vector.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bc.set(vector.array_w)

    # The last rank owns mu_omega, so the state DOFs keep their original numbering.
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

    # Solve [A, column; column.T, 0] [u_omega; mu_omega] = [forcing; 0].
    # The last row enforces integral(u * u_omega) = 0.
    system = PETSc.Mat().createNest([[A, column], [row, None]], comm=comm)
    system.assemble()
    system.convert(PETSc.Mat.Type.AIJ)
    solution, rhs = system.createVecs()
    rhs.set(0.0)
    rhs.array_w[:n_owned] = forcing.array_r

    solver = PETSc.KSP().create(comm)
    try:
        solver.setOptionsPrefix("harmonic_sensitivity_")
        solver.setOperators(system)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.pc.setType(PETSc.PC.Type.LU)
        solver.pc.setFactorSolverType("mumps")
        solver.setFromOptions()
        solver.setErrorIfNotConverged(True)
        solver.solve(rhs, solution)

        tangent = fem.Function(V)
        tangent.x.array[:n_owned] = solution.array_r[:n_owned]
        tangent.x.scatter_forward()
        return tangent.x.array
    finally:
        for obj in (solver, solution, rhs, system, row, column, coupling, forcing, A):
            obj.destroy()


def gpe_pixel_jacobian(V, case, u, tangent):
    """Return the Jacobian of the predicted pixel readings with respect to omega."""
    drho = fem.Function(V)
    drho.x.array[:] = 2 * u.x.array * tangent
    return clean_pixels(drho, case)


def gpe_prediction(V, case, omega, with_jacobian=False):
    """Predict the observations from the GPE ground state and return the Jacobian."""
    u, rho, mu = harmonic_gpe(V, case, omega)
    prediction = clean_pixels(rho, case)
    if not with_jacobian:
        return prediction, None
    tangent = gpe_tangent(V, case, omega, u, mu)
    return prediction, gpe_pixel_jacobian(V, case, u, tangent)


def tf_radius_and_mu(case, omega):
    """Return the TF radius and the chemical potential that give unit mass on the real line."""
    radius = (3 * case.g / (2 * omega**2))**(1 / 3)
    return radius, 0.5 * omega**2 * radius**2


def tf_prediction(V, case, omega, with_jacobian=False):
    """Predict the observations from the exact harmonic TF density.

    Raise CondensateTooLarge if the TF cloud does not fit in the domain.
    """
    radius, mu = tf_radius_and_mu(case, omega)
    x = V.tabulate_dof_coordinates()[:, 0]
    rho = fem.Function(V)
    rho.x.array[:] = np.maximum(mu - 0.5 * omega**2 * x**2, 0.0) / case.g
    check_fits_domain(rho)
    prediction = clean_pixels(rho, case)
    if not with_jacobian:
        return prediction, None

    # mu = omega^2 radius^2 / 2 with radius proportional to omega^(-2/3), so d mu / d omega = 2 mu / (3 omega).
    mu_omega = omega * radius**2 / 3
    drho = fem.Function(V)
    drho.x.array[:] = np.where(rho.x.array > 0, (mu_omega - omega * x**2) / case.g, 0.0)
    return prediction, clean_pixels(drho, case)


def ground_state_energies(V, case, omega):
    """Return the GPE and TF chemical potential and energy per particle for one trap frequency."""
    u, _, gpe_mu = harmonic_gpe(V, case, omega)
    potential = fem.Function(V)
    potential.interpolate(lambda x: harmonic_trap(x, omega))
    gpe_E = energy(u, potential, case.g)

    # Integrating V rho + g rho^2 / 2 for rho = (mu - V) / g over [-radius, radius] gives E in closed form.
    radius, tf_mu = tf_radius_and_mu(case, omega)
    tf_E = (tf_mu**2 * radius - omega**4 * radius**5 / 20) / case.g
    return dict(gpe_mu=gpe_mu, gpe_E=gpe_E, tf_mu=tf_mu, tf_E=tf_E)


##########################################################   Verification diagnostics  #########################################################

def jacobian_discrepancy(predict, omega, t=FD_STEP):
    """Return ||J - J_FD|| / ||J|| between the sensitivity Jacobian and a central difference with step t."""
    _, jacobian = predict(omega, with_jacobian=True)
    central = (predict(omega + t)[0] - predict(omega - t)[0]) / (2 * t)
    return np.linalg.norm(jacobian - central) / np.linalg.norm(jacobian)


##########################################################   MAP inversion  #########################################################

def map_objective(omega, prediction, y, sigma_e):
    residual = (prediction - y) / sigma_e
    return 0.5 * (residual @ residual) + prior_penalty(omega)


def trial_objective(pixels, omega, y, sigma_e):
    """Return the objective at a trial omega, or inf when omega is inadmissible.

    omega is inadmissible when it is not positive or when its condensate does not fit in the domain.
    pixels(omega) returns the predicted readings.
    """
    if omega <= 0:
        return np.inf
    try:
        return map_objective(omega, pixels(omega), y, sigma_e)
    except CondensateTooLarge:
        return np.inf


def gauss_newton_curvature(J):
    """Return the curvature using the Jacobian scaled by the noise std."""
    return J @ J + 1 / OMEGA_PRIOR_STD**2


def gauss_newton(predict, y, sigma_e, max_iter=20):
    """Damped Gauss–Newton from the prior mean.

    Each iteration solves H step = -gradient. Convergence is tested on the full, undamped step:
    the status is "converged" when |step| sqrt(H) <= GN_TOL, i.e. the step is below GN_TOL
    posterior standard deviations. Otherwise alpha is halved from 1 until omega + alpha step is
    admissible (positive, with a condensate that fits in the domain) and lowers the objective.
    If no alpha down to 2^-GN_MAX_HALVINGS does, the status is "line search failed", not converged.

    Return the last iterate, the objective, the number of accepted steps, the status and the history:
    per iteration the objective, the curvature-weighted norm |step| sqrt(H) of the full step and the
    accepted alpha (None on the final iteration).
    """
    omega = OMEGA_PRIOR_MEAN
    history = []
    for iteration in range(max_iter):
        prediction, jacobian = predict(omega, with_jacobian=True)
        cost = map_objective(omega, prediction, y, sigma_e)
        J = jacobian / sigma_e
        gradient = J @ ((prediction - y) / sigma_e) + (omega - OMEGA_PRIOR_MEAN) / OMEGA_PRIOR_STD**2
        hessian = gauss_newton_curvature(J)
        step = -gradient / hessian
        step_norm = abs(step) * np.sqrt(hessian)

        alpha = None
        if step_norm > GN_TOL:
            for damping in 0.5**np.arange(GN_MAX_HALVINGS + 1):
                trial = omega + damping * step
                if trial_objective(lambda w: predict(w)[0], trial, y, sigma_e) < cost:
                    alpha = damping
                    break
        history.append((cost, step_norm, alpha))
        if alpha is None:
            status = "converged" if step_norm <= GN_TOL else "line search failed"
            return omega, cost, iteration, status, history
        omega = trial
    raise RuntimeError(f"Gauss–Newton did not converge in {max_iter} iterations.")


##########################################################   Laplace approximation and MCMC  #########################################################

def random_walk_metropolis(objective, omega_start, proposal_std, num_samples, seed):
    """Sample the posterior, including repeated states.

    Proposals with an infinite objective, i.e. an inadmissible omega, are always rejected.
    """
    rng = np.random.default_rng(seed)
    omega = omega_start
    cost = objective(omega)
    samples = np.empty(num_samples)
    accepted = 0

    for k in range(num_samples):
        proposal = omega + proposal_std * rng.normal()
        if proposal > 0:
            trial_cost = objective(proposal)
            # Compare log(u) to the log posterior ratio for numerical stability.
            if np.log(rng.random()) <= cost - trial_cost:
                omega, cost = proposal, trial_cost
                accepted += 1
        samples[k] = omega

    return samples, accepted / num_samples


def posterior(V, case, model, omega_map, y, sigma_e, seed):
    """Return the posterior results, MAP prediction and wall times."""
    predict = gpe_prediction if model == "GPE" else tf_prediction
    start = perf_counter()
    prediction, jacobian = predict(V, case, omega_map, with_jacobian=True)

    def predict_pixels(omega):
        # Every GPE solve starts from the default initial guess, so the prediction depends on omega only.
        return predict(V, case, omega)[0]

    # Evaluate the Gauss–Newton curvature at the MAP estimate.
    laplace_std = 1 / np.sqrt(gauss_newton_curvature(jacobian / sigma_e))
    laplace_s = perf_counter() - start

    def objective(omega):
        return trial_objective(predict_pixels, omega, y, sigma_e)

    # The chain starts at the MAP estimate, so it needs no burn-in.
    # In one dimension, the proposal std is 2.38 times the posterior std.
    start = perf_counter()
    chain, acceptance = random_walk_metropolis(
        objective, omega_map, 2.38 * laplace_std, MCMC_SAMPLES, seed
    )
    mcmc_s = perf_counter() - start

    # Equal-tailed 95% credible intervals.
    laplace_interval = omega_map + 1.96 * laplace_std * np.array([-1.0, 1.0])
    mcmc_interval = np.quantile(chain, [0.025, 0.975])
    return dict(laplace_std=laplace_std, chain=chain, acceptance=acceptance, ess=effective_sample_size(chain),
                laplace_interval=laplace_interval, mcmc_interval=mcmc_interval,
                prediction=prediction, laplace_s=laplace_s, mcmc_s=mcmc_s)


##########################################################   Run the cases  #########################################################

GROUND_STATE_LABELS = ("True", "GPE MAP", "TF MAP")
GROUND_STATE_COLUMNS = ("omega", "gpe_mu", "gpe_E", "tf_mu", "tf_E")


def run_case(case):
    """Fit both models to one case, print a summary, save the results and draw the figures."""
    V = make_space(-L, L, h=H)
    X, clean, y, sigma_e = generate_data(V, case)
    results = dict(name=case.name, g=case.g, sigma=case.sigma, noise=case.noise, omega_true=OMEGA_TRUE, L=L,
                   X=X, clean=clean, y=y, sigma_e=sigma_e)

    case_index = list(CASES).index(case.name)
    for model_index, (model, predict) in enumerate((("GPE", gpe_prediction), ("TF", tf_prediction))):
        predict_case = partial(predict, V, case)
        start = perf_counter()
        predict_case(OMEGA_PRIOR_MEAN)
        forward_s = perf_counter() - start

        start = perf_counter()
        omega_map, cost, steps, status, history = gauss_newton(predict_case, y, sigma_e)
        gauss_newton_s = perf_counter() - start

        # Give every chain its own random stream so the Metropolis checks are independent.
        seed = [MCMC_SEED, case_index, model_index]
        post = posterior(V, case, model, omega_map, y, sigma_e, seed)
        results.update({
            f"{model}_omega_map": omega_map, f"{model}_cost": cost, f"{model}_steps": steps, f"{model}_status": status,
            # One row (objective, step norm, alpha) per iteration, with alpha = nan on the final one.
            f"{model}_history": np.array([(c, n, np.nan if a is None else a) for c, n, a in history]),
            f"{model}_jacobian_error": jacobian_discrepancy(predict_case, omega_map),
            f"{model}_forward_s": forward_s, f"{model}_gauss_newton_s": gauss_newton_s,
            **{f"{model}_{key}": value for key, value in post.items()},
        })

    # Energy and chemical potential per particle at the true and the estimated frequencies.
    omegas = [OMEGA_TRUE, *(results[f"{model}_omega_map"] for model in MODELS)]
    states = [dict(omega=omega, **ground_state_energies(V, case, omega)) for omega in omegas]
    results["ground_states"] = np.array([[state[key] for key in GROUND_STATE_COLUMNS] for state in states])

    if V.mesh.comm.rank == 0:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{case.name}.npz"
        np.savez(path, **results)
        print(f"Saved {path}")
        print_case(results, V.mesh.comm.size)
        plot_case(results)
    return results


def print_case(results, processes):
    """Print the recovery of omega, the credible intervals and the verification diagnostics of one case."""
    print(f"\n{results['name']}: omega_true={OMEGA_TRUE:g}, g={results['g']:g}, sigma={results['sigma']:g}, "
          f"noise={results['noise']:.0%}, sigma_e={results['sigma_e']:.3e}")
    print(f"h={H:g}, {NUM_PIXELS} pixels, {MCMC_SAMPLES} MCMC samples, noise seed {SEED}, "
          f"MCMC seed {MCMC_SEED}, {processes} MPI process(es)")

    print("\nRecovery of omega")
    print(f"{'Model':<6}{'MAP':>10}{'Rel. error':>12}{'Laplace std':>13}{'MCMC mean':>11}"
          f"{'MCMC std':>10}{'Accept':>8}{'ESS':>8}")
    for model in MODELS:
        omega, chain = results[f"{model}_omega_map"], results[f"{model}_chain"]
        print(f"{model:<6}{omega:10.6f}{abs(omega - OMEGA_TRUE) / OMEGA_TRUE:12.3e}"
              f"{results[f'{model}_laplace_std']:13.6f}{chain.mean():11.6f}{chain.std(ddof=1):10.6f}"
              f"{results[f'{model}_acceptance']:8.1%}{results[f'{model}_ess']:8.0f}", flush=True)

    print("\n95% credible intervals (does it contain omega_true?)")
    for model in MODELS:
        for method in ("laplace", "mcmc"):
            low, high = results[f"{model}_{method}_interval"]
            verdict = "yes" if low <= OMEGA_TRUE <= high else "no"
            print(f"{model:<6}{method.upper() if method == 'mcmc' else 'Laplace':<9}"
                  f"[{low:.6f}, {high:.6f}]  {verdict}")

    print(f"\nJacobian check at the MAP: ||J - J_FD|| / ||J|| with central differences, t = {FD_STEP:g}")
    for model in MODELS:
        print(f"{model:<6}{results[f'{model}_jacobian_error']:.3e}")

    print("\nGauss–Newton iterations (step norm in the curvature, i.e. posterior std units)")
    print(f"{'Model':<6}{'Iter':>5}{'Objective':>14}{'Step norm':>12}{'alpha':>8}")
    for model in MODELS:
        for k, (objective, step_norm, alpha) in enumerate(results[f"{model}_history"]):
            damping = f"{alpha:8g}" if np.isfinite(alpha) else f"{'stop':>8}"
            print(f"{model if k == 0 else '':<6}{k:5d}{objective:14.4f}{step_norm:12.3e}{damping}")
        print(f"{'':<6}status: {results[f'{model}_status']}")

    print("\nGround state per particle")
    print(f"{'Omega':<9}{'Value':>10}{'GPE mu':>12}{'GPE E':>12}{'TF mu':>12}{'TF E':>12}")
    for label, (omega, gpe_mu, gpe_E, tf_mu, tf_E) in zip(GROUND_STATE_LABELS, results["ground_states"]):
        print(f"{label:<9}{omega:10.6f}{gpe_mu:12.6f}{gpe_E:12.6f}{tf_mu:12.6f}{tf_E:12.6f}", flush=True)

    print("\nWall time (s)")
    print(f"{'Model':<6}{'Forward':>12}{'Gauss–Newton':>15}{'Laplace':>12}{'MCMC':>12}")
    for model in MODELS:
        print(f"{model:<6}{results[f'{model}_forward_s']:12.4f}"
              f"{results[f'{model}_gauss_newton_s']:15.4f}{results[f'{model}_laplace_s']:12.4f}"
              f"{results[f'{model}_mcmc_s']:12.4f}", flush=True)
    speedups = [results[f"GPE_{stage}_s"] / results[f"TF_{stage}_s"]
                for stage in ("forward", "gauss_newton", "laplace", "mcmc")]
    print(f"{'GPE/TF':<6}{speedups[0]:12.0f}{speedups[1]:15.0f}{speedups[2]:12.0f}{speedups[3]:12.0f}", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        run_case(CASES[name])
