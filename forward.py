"""Forward model of the one-dimensional Gross–Pitaevskii (GP) problem and the camera.

The ground state of

    -u''/2 + V u + g u^3 = mu u   on (-L, L),   u(-L) = u(L) = 0,   integral of u^2 = 1

is computed with the normalised gradient flow discretised by backward Euler (Bao & Du, 2004)
on P1 finite elements. The interval stands in for the real line, so solve_gpe raises
CondensateTooLarge when the ground state reaches the walls. The camera blurs the density
rho = u^2 with a Gaussian point spread function and integrates it over equal pixels.

    python forward.py   # print GP and Thomas–Fermi ground-state quantities of V = x^2 / 2
"""

import numpy as np
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from ufl import TestFunction, TrialFunction, dx, grad, inner


##########################################################   Mesh, function space and boundary conditions  #########################################################

def make_space(xmin=-15.0, xmax=15.0, h=0.01, comm=MPI.COMM_WORLD):
    """Return the P1 space on a uniform mesh of (xmin, xmax) with spacing h."""
    nx = int(np.ceil((xmax - xmin) / h))
    domain = mesh.create_interval(comm, nx, [xmin, xmax])
    return fem.functionspace(domain, ("Lagrange", 1))


def boundary_conditions(V):
    """Return the boundary DOFs and the homogeneous Dirichlet condition on them."""
    domain = V.mesh
    domain.topology.create_connectivity(0, 1)
    boundary_dofs = fem.locate_dofs_topological(
        V, 0, mesh.exterior_facet_indices(domain.topology)
    )
    bc = fem.dirichletbc(0.0, boundary_dofs, V)
    return boundary_dofs, bc


##########################################################   Domain check  #########################################################

# The interval stands in for the real line, so the condensate must have decayed well before the walls:
# within WALL_MARGIN of a wall its density must stay below WALL_TOL times its peak. The walls then change
# the camera readings far less than the noise, which is at least 1% of the peak reading.
WALL_MARGIN = 1.0
WALL_TOL = 1e-6


class CondensateTooLarge(ValueError):
    """The condensate reaches the walls, so the finite domain changes the ground state."""


def check_fits_domain(rho, margin=WALL_MARGIN, tol=WALL_TOL):
    """Raise CondensateTooLarge if the density within margin of a wall exceeds tol times its peak."""
    V = rho.function_space
    comm = V.mesh.comm
    num_owned = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:num_owned, 0]
    values = rho.x.array[:num_owned]
    xmin = comm.allreduce(x.min(initial=np.inf), op=MPI.MIN)
    xmax = comm.allreduce(x.max(initial=-np.inf), op=MPI.MAX)
    near_wall = np.minimum(x - xmin, xmax - x) <= margin
    edge = comm.allreduce(values[near_wall].max(initial=0.0), op=MPI.MAX)
    peak = comm.allreduce(values.max(initial=0.0), op=MPI.MAX)
    if edge > tol * peak:
        raise CondensateTooLarge(
            f"The condensate does not fit in [{xmin:g}, {xmax:g}]: within {margin:g} of a wall its density "
            f"reaches {edge / peak:.1e} times its peak, above {tol:g}. Enlarge the domain."
        )


##########################################################   Helper functions  #########################################################

def integrate(expr, domain):
    local_value = fem.assemble_scalar(fem.form(expr * dx))
    return domain.comm.allreduce(local_value, op=MPI.SUM)


def normalize(f):
    f.x.scatter_forward()
    f.x.array[:] /= np.sqrt(integrate(f**2, f.function_space.mesh))


def energy(u, potential, beta, kinetic=0.5):
    """Return the GP energy per particle of the normalised state u."""
    return integrate(
        kinetic * inner(grad(u), grad(u)) + potential * u**2 + 0.5 * beta * u**4,
        u.function_space.mesh,
    )


##########################################################   Ground state: normalised gradient flow  #########################################################

def solve_gpe(space, potential, g=100.0, dt=0.1, tol=1.0e-8, initial=None):
    """Return the GP ground state u, its density rho = u^2 and its chemical potential mu.

    potential is a callable V(x) for interpolation. The flow stops when the energy changes by
    less than tol between two steps. Without an initial state it starts from the harmonic-oscillator
    ground state pi^(-1/4) exp(-x^2 / 2). Raise CondensateTooLarge if the ground state reaches the walls.
    """
    V = space
    domain = V.mesh

    # Trapping potential
    potential_h = fem.Function(V)
    potential_h.interpolate(potential)
    # Set the minimum to zero for the backward Euler solve.
    potential_min = domain.comm.allreduce(potential_h.x.array.min(initial=np.inf), op=MPI.MIN)
    potential_h.x.array[:] -= potential_min
    potential_h.x.scatter_forward()

    # Initial guess (Bao & Du): pi^(-1/4) exp(-x^2/2)
    u = fem.Function(V)
    if initial is None:
        u.interpolate(lambda x: np.pi**(-1/4) * np.exp(-x[0]**2 / 2))
    else:
        u.x.array[:] = initial.x.array

    # Zero Dirichlet conditions
    boundary_dofs, bc = boundary_conditions(V)
    u.x.array[boundary_dofs] = 0.0
    normalize(u)

    # Backward Euler step of the normalised gradient flow
    v, w = TrialFunction(V), TestFunction(V)
    a = (
        v * w + dt * (0.5 * inner(grad(v), grad(w)) + potential_h * v * w + g * u**2 * v * w)
    ) * dx
    L = u * w * dx
    problem = LinearProblem(
        a, L, bcs=[bc], petsc_options_prefix="gpe_forward_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"},
    )

    # Compile the mass and energy forms once. They act on u, so each step reuses them with the new
    # values. They are the forms that normalize and energy build, so the result is the same.
    mass_form = fem.form(u**2 * dx)
    energy_form = fem.form((0.5 * inner(grad(u), grad(u)) + potential_h * u**2 + 0.5 * g * u**4) * dx)

    def total(form):
        return domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)

    E_old = total(energy_form)
    energy_error = np.inf
    while energy_error > tol:
        u_tilde = problem.solve()
        u.x.array[:] = u_tilde.x.array
        u.x.scatter_forward()
        u.x.array[:] /= np.sqrt(total(mass_form))
        E = total(energy_form)
        energy_error = abs(E - E_old)
        E_old = E

    mu = integrate(0.5 * inner(grad(u), grad(u)) + potential_h * u**2 + g * u**4, domain)
    mu += potential_min

    # Density rho = |u|^2 at the nodes
    rho = fem.Function(V)
    rho.x.array[:] = u.x.array**2
    check_fits_domain(rho)
    return u, rho, mu


##########################################################   Camera: blurred, pixelated, noisy density  #########################################################

def observe_density(rho, h, sigma, m, sigma_e, seed=None):
    """Return the pixel centres, the noise-free readings and the noisy readings of m equal pixels.

    The density is blurred with a Gaussian point spread function of width sigma and integrated
    over each pixel with the midpoint rule. sigma_e is the standard deviation of the additive
    Gaussian noise, drawn with the given seed.
    """
    # Find the mesh nodes and domain bounds.
    V = rho.function_space
    domain = V.mesh
    comm = domain.comm
    num_owned = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:num_owned, 0]  # mesh node positions

    xmin = comm.allreduce(x.min(initial=np.inf), op=MPI.MIN)
    xmax = comm.allreduce(x.max(initial=-np.inf), op=MPI.MAX)
    length = xmax - xmin

    # Fit m equal camera pixels across the domain.
    delta = length / m  # width of each pixel
    X = xmin + delta * (np.arange(m) + 0.5)  # positions of the pixel centres

    # Mass represented by each interior mesh node.
    interior = (xmin < x) & (x < xmax)
    x_nodes = x[interior]
    node_mass = h * rho.x.array[:num_owned][interior]  # node mass = density * dx

    blurred_local = np.empty(m)
    for j, centre in enumerate(X):
        # Gaussian point spread function from each node to this centre.
        distance = centre - x_nodes
        psf = np.exp(-0.5 * (distance / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)

        # Blur by adding the weighted node masses at this centre.
        blurred_local[j] = np.sum(psf * node_mass)

    blurred = np.empty_like(blurred_local)
    comm.Allreduce(blurred_local, blurred, op=MPI.SUM)

    # Midpoint rule for the signal over each pixel.
    clean = delta * blurred

    if comm.rank == 0:
        noise = np.random.default_rng(seed).normal(0.0, sigma_e, size=m)
        y = clean + noise
    else:
        y = None
    return X, clean, comm.bcast(y, root=0)


if __name__ == "__main__":
    # Ground states of the harmonic trap V(x) = x^2 / 2 for a range of interaction strengths g.
    V = make_space(h=0.01)

    def V0(x):
        return 0.5 * x[0]**2

    potential = fem.Function(V)
    potential.interpolate(V0)

    rows = []
    for g in (3.1371, 12.5484, 31.371, 62.742, 156.855, 313.71):
        u, rho, mu = solve_gpe(V, V0, g=g, tol=1e-13)
        E = energy(u, potential, g)
        # Exact Thomas–Fermi values for this trap: mu = (3 g / (4 sqrt(2)))^(2/3) and E = 3 mu / 5.
        mu_tf = (3 * g / (4 * np.sqrt(2)))**(2 / 3)
        rows.append((g, mu, E, mu_tf, 0.6 * mu_tf))

    if V.mesh.comm.rank == 0:
        print("Ground state per particle, V(x) = x^2 / 2 on [-15, 15], h = 0.01")
        print(f"{'g':>10}{'GP mu':>13}{'GP E':>13}{'TF mu':>13}{'TF E':>13}")
        for row in rows:
            print(f"{row[0]:10g}" + "".join(f"{value:13.6f}" for value in row[1:]))
