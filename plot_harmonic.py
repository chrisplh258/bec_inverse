"""Draw the figures of the harmonic-trap verification experiment.

inverse_harmonic.py calls plot_case after each run. The figures can also be redrawn later from
the saved results, without recomputing:

    python plot_harmonic.py            # redraw every case saved in results/harmonic/
    python plot_harmonic.py baseline   # redraw one case

Each case gets four figures in figures/harmonic/<case>/, as PNG and PDF: the MAP fits to the
camera readings (fit), the posterior of omega (posterior) and the Metropolis chain of each
model (trace_gpe, trace_tf).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).with_name("results") / "harmonic"
FIGURES_DIR = Path(__file__).with_name("figures") / "harmonic"

MODELS = ("GPE", "TF")
COLORS = {"GPE": "#2a78d6", "TF": "#eb6834"}
STYLES = {"GPE": "-", "TF": "--"}
INK, MUTED, BAND = "#52514e", "#898781", "#f0efec"
STYLE = {
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.edgecolor": "#c3c2bc", "grid.color": "#e1e0d9", "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 9,
}


def plot_case(results):
    """Save the fit, posterior and each MCMC trace of one case as separate figures."""
    name = str(results["name"])
    g, sigma, noise = float(results["g"]), float(results["sigma"]), float(results["noise"])
    omega_true, L = float(results["omega_true"]), float(results["L"])
    setting = rf"{name.replace('_', ' ').capitalize()} case: $\beta = {g:g}$, blur $\sigma = {sigma:g}$, {noise:.0%} noise"
    X = results["X"]
    clean = results["clean"]
    xmax = min(L, np.max(np.abs(X[clean > 1e-3 * clean.max()])) + 1)
    x_trap = np.linspace(-xmax, xmax, 200)

    with plt.rc_context(STYLE):
        fit_fig, fit = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
        posterior_fig, density = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
        figures = {"fit": fit_fig, "posterior": posterior_fig}

        trap = fit.twinx()
        trap.spines["right"].set_visible(True)
        trap_line, = trap.plot(x_trap, 0.5 * omega_true**2 * x_trap**2, color=INK, ls=":", label="True trap")
        trap.set(ylabel=r"Trap potential $V(x)$", ylim=(0, None))
        fit.scatter(X, results["y"], s=9, color=MUTED, alpha=0.5, linewidths=0, label="Noisy readings")

        for model in MODELS:
            color = COLORS[model]
            fit.plot(X, results[f"{model}_prediction"], color=color, ls=STYLES[model], lw=2, label=f"{model} MAP")
            chain = results[f"{model}_chain"]
            omega_map = float(results[f"{model}_omega_map"])
            std = float(results[f"{model}_laplace_std"])
            grid = np.linspace(omega_map - 4.5 * std, omega_map + 4.5 * std, 400)
            gaussian = np.exp(-0.5 * ((grid - omega_map) / std)**2) / (np.sqrt(2 * np.pi) * std)
            bins = np.linspace(min(chain.min(), grid[0]), max(chain.max(), grid[-1]), 21)
            height, edges = np.histogram(chain, bins=bins, density=True)
            density.stairs(height, edges, fill=True, color=color, alpha=0.18, label=f"{model} MCMC")
            density.stairs(height, edges, color=color, lw=0.9, alpha=0.75)
            density.plot(grid, gaussian, color=color, lw=2.2, ls=STYLES[model], label=f"{model} Laplace")

            trace_fig, trace = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
            trace.axhspan(omega_map - 1.96 * std, omega_map + 1.96 * std, color=BAND, label="Laplace 95% interval")
            trace.axhline(omega_map, color=INK, ls=":", lw=1, label="MAP")
            trace.step(np.arange(1, chain.size + 1), chain, where="post", color=color, lw=1)
            acceptance = float(results[f"{model}_acceptance"])
            trace.set(title=rf"{model} Metropolis chain for $\omega$, {acceptance:.0%} of proposals accepted"
                            f"\n{setting}",
                      xlabel="MCMC step", ylabel=r"Frequency $\omega$")
            trace.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
            figures[f"trace_{model.lower()}"] = trace_fig

        fit.set(title=f"GPE and Thomas–Fermi MAP fits to the camera readings\n{setting}", xlabel=r"Position $x$",
                ylabel="Pixel reading", xlim=(-xmax, xmax))
        fit.grid(axis="y")
        fit_handles, _ = fit.get_legend_handles_labels()
        fit.legend(handles=[*fit_handles, trap_line], ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))

        samples = results[f"{MODELS[0]}_chain"].size
        density.axvline(omega_true, color=INK, ls=":", lw=1.4, label=r"True $\omega$")
        density.set(title=rf"Posterior of the trap frequency $\omega$ from {samples} MCMC samples"
                          f"\n{setting}", xlabel=r"Frequency $\omega$",
                    ylabel="Posterior density", ylim=(0, None))
        density.grid(axis="y")
        density.legend(ncols=2)

        folder = FIGURES_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        for figure_name, figure in figures.items():
            for suffix in ("png", "pdf"):
                figure.savefig(folder / f"{figure_name}.{suffix}", dpi=220)
            plt.close(figure)
    print(f"Saved the figures of {name} in {folder}", flush=True)


def load_case(name):
    with np.load(RESULTS_DIR / f"{name}.npz") as data:
        return dict(data)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(path.stem for path in RESULTS_DIR.glob("*.npz"))
    if not names:
        print(f"No results in {RESULTS_DIR}. Run python inverse_harmonic.py first.")
    for name in names:
        plot_case(load_case(name))
