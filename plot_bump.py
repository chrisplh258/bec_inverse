"""Draw the Gaussian-bump figures and tables from the results that inverse_bump.py saves in results/bump/.

inverse_bump.py calls plot_case after each case, and plot_summary and plot_paper after a run of
every case. Everything can also be redrawn later from the saved results, without recomputing:

    python plot_bump.py baseline   # the single-panel figures of one case, in figures/bump/baseline/
    python plot_bump.py summary    # the tables in results/bump/ and the study figures in figures/bump/<study>/
    python plot_bump.py paper      # the four multi-panel figures of the report, in figures/bump/paper/
    python plot_bump.py            # all of the above for every saved case

Every figure is saved as PNG and PDF.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from inverse_bump import (CASES, L, MCMC_ADAPT, MODELS, PARAMETERS, RESULTS_DIR, STUDIES, STUDIES_WITH_BASELINE,
                          bump, statistics, strength)

FIGURES_DIR = Path(__file__).with_name("figures") / "bump"

COLORS = {"GP": "#2a78d6", "TF": "#eb6834"}
STYLES = {"GP": "-", "TF": "--"}
INK, MUTED, BAND = "#52514e", "#898781", "#f0efec"
LABELS = (r"$A$", r"$x_0$", r"$w$")
NAMES = ("amplitude", "position", "width")
KEYS = ("A", "x0", "w")
SIZE = (6.4, 4.3)
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.edgecolor": "#c3c2bc", "grid.color": "#e1e0d9", "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 8.5, "axes.titlesize": 10, "axes.titlelocation": "left",
})


def new_figure(size=SIZE):
    return plt.subplots(figsize=size, layout="constrained")


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def case_line(results, realisation=True):
    """Return the settings of a case, and the noise realisation that the figure shows."""
    line = (rf"$g = {float(results['g']):g}$, $A = {results['theta_true'][0]:.4g}$, $w = {float(results['w']):g}$, "
            rf"$\sigma = {float(results['sigma']):g}$, {float(results['noise']):.0%} noise, "
            rf"$\delta = {float(results['delta']):g}$")
    return f"{line}, noise realisation {int(results['representative'])}" if realisation else line


def has_mcmc(results):
    return bool(results["mcmc"])


def pooled(results, model):
    """Return the samples of all MCMC chains of one model as one array with a row per sample."""
    return results[f"{model}_chain"].reshape(-1, len(PARAMETERS))


def shades(color, count):
    """Return count shades of a colour, from the colour itself towards white."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return [tuple(rgb + (1 - rgb) * t) for t in np.linspace(0, 0.6, count)]


##########################################################   Figures of one case  #########################################################

def plot_case(results):
    folder = FIGURES_DIR / str(results["name"])
    plot_perturbation(results, folder)
    plot_observations(results, folder)
    plot_marginals(results, folder)
    plot_potential_density(results, folder)
    plot_joints(results, folder)
    if has_mcmc(results):
        plot_traces(results, folder)
    plot_realisations(results, folder)
    print(f"Saved the figures of {str(results['name'])} in {folder}", flush=True)


def draw_perturbation(ax, results, lw=2.0):
    """Draw the true and reconstructed perturbation V - V_0 with pointwise 95% credible bands."""
    rep = int(results["representative"])
    x = results["x_band"]
    source = "mcmc" if has_mcmc(results) else "laplace"
    ax.plot(x, bump(x, results["theta_true"]), color=INK, ls="--", lw=0.8 * lw, label="Truth")
    for model in MODELS:
        low, high = results[f"{model}_band_{source}"]
        ax.fill_between(x, low, high, color=COLORS[model], alpha=0.2, lw=0,
                        label=f"{model} 95% band ({'MCMC' if source == 'mcmc' else 'Laplace'})")
        ax.plot(x, bump(x, results[f"{model}_theta_map"][rep]), color=COLORS[model], ls=STYLES[model], lw=lw,
                label=f"{model} MAP")
    ax.set(xlabel="Position $x$", ylabel="$V - V_0$", xlim=(x[0], x[-1]))
    ax.grid(axis="y")


def reading_range(results):
    """Return the half-width of the window that holds the cloud, one unit beyond its last visible reading."""
    X, clean = results["X"], results["clean"]
    return min(L, np.max(np.abs(X[clean > 1e-3 * clean.max()])) + 1)


def draw_observations(ax, results, lw=1.8, marker_size=10):
    """Draw the noisy and noise-free camera readings with the MAP predictions."""
    rep = int(results["representative"])
    X, clean, y = results["X"], results["clean"], results["y_rep"]
    xmax = reading_range(results)
    ax.scatter(X, y, s=marker_size, color=MUTED, alpha=0.6, linewidths=0, label="Noisy readings")
    ax.plot(X, clean, color=INK, lw=0.55 * lw, label="Noise-free readings")
    for model in MODELS:
        ax.plot(X, results[f"{model}_prediction"][rep], color=COLORS[model], ls=STYLES[model], lw=lw,
                label=f"{model} MAP prediction")
    ax.set(xlabel="Position $x$", ylabel="Pixel reading", xlim=(-xmax, xmax))
    ax.grid(axis="y")


def draw_residuals(ax, results, lw=1.6):
    """Draw the MAP predictions minus the noise-free readings, in noise standard deviations."""
    rep = int(results["representative"])
    X, clean = results["X"], results["clean"]
    sigma_e = float(results["sigma_e"])
    xmax = reading_range(results)
    ax.axhspan(-1, 1, color=BAND, label=r"$\pm 1$ noise standard deviation")
    ax.axhline(0, color=INK, lw=0.5 * lw)
    largest = 0.0
    for model in MODELS:
        difference = (results[f"{model}_prediction"][rep] - clean) / sigma_e
        largest = max(largest, np.max(np.abs(difference)))
        ax.plot(X, difference, color=COLORS[model], ls=STYLES[model], lw=lw, label=model)
    # Leave room above and below the band, so that it reads as a band.
    limit = max(1.6, 1.15 * largest)
    ax.set(xlabel="Position $x$", ylabel=r"Difference $/\ \sigma_e$", xlim=(-xmax, xmax), ylim=(-limit, limit))


def draw_marginal(ax, results, j, lw=2.0):
    """Draw the marginal posterior of parameter j: Laplace density, with the MCMC histogram when sampled."""
    rep = int(results["representative"])
    for model in MODELS:
        mean, std = results[f"{model}_theta_map"][rep, j], results[f"{model}_std"][rep, j]
        low, high = mean - 4.5 * std, mean + 4.5 * std
        if has_mcmc(results):
            chain = pooled(results, model)[:, j]
            low, high = min(low, chain.min()), max(high, chain.max())
            height, edges = np.histogram(chain, bins=30, density=True)
            ax.stairs(height, edges, fill=True, color=COLORS[model], alpha=0.18, label=f"{model} MCMC")
            ax.stairs(height, edges, color=COLORS[model], lw=0.4 * lw, alpha=0.7)
        grid = np.linspace(low, high, 400)
        gaussian = np.exp(-0.5 * ((grid - mean) / std)**2) / (np.sqrt(2 * np.pi) * std)
        ax.plot(grid, gaussian, color=COLORS[model], ls=STYLES[model], lw=lw, label=f"{model} Laplace")
    ax.axvline(results["theta_true"][j], color=INK, ls="--", lw=0.65 * lw, label="Truth")
    ax.set(xlabel=LABELS[j], ylabel="Posterior density", ylim=(0, None))
    ax.grid(axis="y")


def plot_perturbation(results, folder):
    """The true and reconstructed perturbation V - V_0 with pointwise 95% credible bands."""
    fig, ax = new_figure()
    draw_perturbation(ax, results)
    ax.set_title(f"Reconstructed perturbation\n{case_line(results)}")
    ax.legend()
    save(fig, folder, "perturbation")


def plot_observations(results, folder):
    """The camera readings with the MAP predictions, and the predictions minus the noise-free readings."""
    fig, ax = new_figure()
    draw_observations(ax, results)
    ax.set_title(f"Camera readings and MAP predictions\n{case_line(results)}")
    ax.legend()
    save(fig, folder, "observations")

    fig, ax = new_figure((6.4, 3.4))
    draw_residuals(ax, results)
    ax.set_title(f"MAP prediction minus noise-free readings\n{case_line(results)}")
    ax.legend(ncols=3, loc="lower right")
    save(fig, folder, "prediction_residuals")


def plot_marginals(results, folder):
    """The marginal posterior of each parameter: Laplace density, with the MCMC histogram when sampled."""
    for j in range(len(PARAMETERS)):
        fig, ax = new_figure()
        draw_marginal(ax, results, j)
        ax.set_title(f"Posterior of the {NAMES[j]} {LABELS[j]}\n{case_line(results)}")
        ax.legend()
        save(fig, folder, f"marginal_{KEYS[j]}")


def plot_potential_density(results, folder):
    """Trap potentials and ground-state densities of the truth and the MAP estimates, in full and near the bump."""
    rep = int(results["representative"])
    x_data, rho_true, x = results["x_data"], results["rho_true"], results["x_inv"]
    xmax = min(L, np.max(np.abs(x_data[rho_true > 1e-4 * rho_true.max()])) + 0.5)
    x0, w = float(results["x0"]), float(results["w"])
    traps = {"Truth": results["theta_true"], **{f"{model} MAP": results[f"{model}_theta_map"][rep] for model in MODELS}}
    mu = {"Truth": float(results["mu_true"]), "GP MAP": float(results["GP_mu_map"]),
          "TF MAP": float(results["TF_mu_map"])}
    colors = {"Truth": INK, "GP MAP": COLORS["GP"], "TF MAP": COLORS["TF"]}
    styles = {"Truth": "--", "GP MAP": STYLES["GP"], "TF MAP": STYLES["TF"]}

    for zoom, xlim in ((False, (-xmax, xmax)), (True, (x0 - max(1.5, 4 * w), x0 + max(1.5, 4 * w)))):
        suffix, where = ("_zoom", " near the bump") if zoom else ("", "")
        fig, ax = new_figure()
        x_plot = np.linspace(*xlim, 1201)
        for label, theta in traps.items():
            ax.plot(x_plot, 0.5 * x_plot**2 + bump(x_plot, theta), color=colors[label], ls=styles[label],
                    lw=1.6 if label == "Truth" else 2, label=f"{label} trap")
            if not zoom:
                ax.axhline(mu[label], color=colors[label], ls=styles[label], lw=0.8, alpha=0.7)
        title = f"Trap potential{where}" + ("" if zoom else ", thin lines: chemical potentials")
        ax.set(title=f"{title}\n{case_line(results)}", xlabel="Position $x$", ylabel="$V(x)$", xlim=xlim)
        if not zoom:
            ax.set_ylim(0, 1.4 * max(mu.values()))
        ax.grid(axis="y")
        ax.legend(loc="upper center")
        save(fig, folder, f"potential{suffix}")

        fig, ax = new_figure()
        ax.plot(x_data, rho_true, color=INK, ls="--", lw=1.6, label="GP, true trap (data)")
        ax.plot(x, results["GP_rho_map"], color=COLORS["GP"], lw=2, label="GP at its MAP")
        ax.plot(x, results["TF_rho_map"], color=COLORS["TF"], ls="--", lw=2, label="TF at its MAP")
        ax.plot(x, results["TF_rho_true"], color=COLORS["TF"], ls="-.", lw=1.2, alpha=0.8, label="TF, true trap")
        inside = (x_data >= xlim[0]) & (x_data <= xlim[1])
        ax.set(title=f"Ground-state density{where}, before blur and pixels\n{case_line(results)}",
               xlabel="Position $x$", ylabel=r"Density $\rho(x)$", xlim=xlim,
               ylim=(0.9 * rho_true[inside].min(), None) if zoom else (0, None))
        ax.grid(axis="y")
        ax.legend(loc="lower left" if zoom else "upper left")
        save(fig, folder, f"density{suffix}")


def laplace_ellipse(mean, cov):
    """Return the boundary of the 95% region of a two-dimensional Gaussian."""
    t = np.linspace(0, 2 * np.pi, 200)
    radius = np.sqrt(-2 * np.log(0.05))
    return mean[:, None] + radius * np.linalg.cholesky(cov) @ np.array([np.cos(t), np.sin(t)])


def draw_joint(ax, results, i, j, lw=1.8, truth_lw=1.0, marker_size=3):
    """Draw the joint posterior of parameters i and j: Laplace 95% ellipses, with the MCMC samples when sampled.

    Returns the posterior correlation of each model, from the samples when there are any.
    """
    rep = int(results["representative"])
    correlations = {}
    for model in MODELS:
        if has_mcmc(results):
            chain = pooled(results, model)
            ax.scatter(chain[:, i], chain[:, j], s=marker_size, color=COLORS[model], alpha=0.2, linewidths=0,
                       rasterized=True, label=f"{model} MCMC samples")
            correlations[model] = np.corrcoef(chain[:, i], chain[:, j])[0, 1]
        else:
            correlations[model] = results[f"{model}_corr"][rep, i, j]
        cov = results[f"{model}_cov"][rep][np.ix_([i, j], [i, j])]
        ax.plot(*laplace_ellipse(results[f"{model}_theta_map"][rep][[i, j]], cov), color=COLORS[model],
                ls=STYLES[model], lw=lw, label=f"{model} Laplace 95% region")
    ax.axvline(results["theta_true"][i], color=INK, ls="--", lw=truth_lw)
    ax.axhline(results["theta_true"][j], color=INK, ls="--", lw=truth_lw, label="Truth")
    ax.set(xlabel=LABELS[i], ylabel=LABELS[j])
    return correlations


def plot_joints(results, folder):
    """The joint posterior of each parameter pair: Laplace 95% ellipses, with MCMC samples when sampled."""
    for i, j in ((0, 1), (0, 2), (1, 2)):
        fig, ax = new_figure((5.6, 4.6))
        correlations = draw_joint(ax, results, i, j)
        source = "MCMC" if has_mcmc(results) else "Laplace"
        listed = ", ".join(f"{model} {value:+.2f}" for model, value in correlations.items())
        ax.set_title(f"Joint posterior of {LABELS[i]} and {LABELS[j]}, {source} correlation {listed}"
                     f"\n{case_line(results)}")
        ax.legend(markerscale=4, fontsize=7.5)
        save(fig, folder, f"joint_{KEYS[i]}_{KEYS[j]}")


def plot_traces(results, folder):
    """The Metropolis traces of every chain, one figure per model and parameter."""
    rep = int(results["representative"])
    for model in MODELS:
        chains = results[f"{model}_chain"]
        steps = np.arange(1, chains.shape[1] + 1)
        acceptance = results[f"{model}_acceptance"].mean()
        for j in range(len(PARAMETERS)):
            fig, ax = new_figure((6.4, 3.4))
            mean, std = results[f"{model}_theta_map"][rep, j], results[f"{model}_std"][rep, j]
            ax.axhspan(mean - 1.96 * std, mean + 1.96 * std, color=BAND, label="Laplace 95% interval")
            ax.axhline(results["theta_true"][j], color=INK, ls="--", lw=1, label="Truth")
            for chain, color in zip(chains, shades(COLORS[model], len(chains))):
                ax.step(steps, chain[:, j], where="post", color=color, lw=0.7)
            ax.set(title=rf"{model}: {len(chains)} chains for {LABELS[j]}, ESS {results[f'{model}_ess'][j]:.0f}, "
                         rf"$\hat R = {results[f'{model}_rhat'][j]:.3f}$, {acceptance:.0%} accepted"
                         f"\n{case_line(results)}",
                   xlabel=f"MCMC step in each chain, after {MCMC_ADAPT} warm-up steps", ylabel=LABELS[j])
            ax.legend(ncols=2, loc="upper right")
            save(fig, folder, f"trace_{model}_{KEYS[j]}")


def plot_realisations(results, folder):
    """The MAP estimates and Laplace 95% intervals of every noise realisation, one figure per parameter."""
    r = np.arange(results["GP_theta_map"].shape[0])
    seeds = results["seeds"]
    for j in range(len(PARAMETERS)):
        fig, ax = new_figure((6.4, 3.8))
        for offset, model in zip((-0.12, 0.12), MODELS):
            theta, std = results[f"{model}_theta_map"][:, j], results[f"{model}_std"][:, j]
            ok = results[f"{model}_status"] == "converged"
            ax.errorbar(r[ok] + offset, theta[ok], yerr=1.96 * std[ok], fmt="o", ms=4, color=COLORS[model],
                        elinewidth=1.2, capsize=2, label=f"{model} MAP with Laplace 95% interval")
            if (~ok).any():
                ax.plot(r[~ok] + offset, theta[~ok], "x", color=COLORS[model], label=f"{model} not converged")
        ax.axhline(results["theta_true"][j], color=INK, ls="--", lw=1.2, label="Truth")
        ax.set(title=f"MAP estimates of the {NAMES[j]} {LABELS[j]} for each noise realisation"
                     f"\n{case_line(results, realisation=False)}",
               xlabel="Noise seed", ylabel=LABELS[j])
        ax.set_xticks(r, labels=[str(seed) for seed in seeds])
        ax.grid(axis="y")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        save(fig, folder, f"realisations_{KEYS[j]}")


##########################################################   Study figures across cases  #########################################################

def load_results():
    results = {}
    for name in CASES:
        path = RESULTS_DIR / f"{name}.npz"
        if path.exists():
            with np.load(path) as data:
                results[name] = dict(data)
    return results


def study_cases(all_results, study):
    """Return the saved results of one study. The width, noise and prior studies include the baseline."""
    names = (["baseline"] if study in STUDIES_WITH_BASELINE else []) + [case.name for case in STUDIES[study]]
    return [all_results[name] for name in names if name in all_results]


# What each study varies: folder name, axis label, the value of a case, and the phrase for the titles.
STUDY_AXES = {
    "g": ("interaction_strength", "Interaction strength $g$", lambda c: float(c["g"]), "$g$"),
    "w": ("width", r"$w / \xi_0$", lambda c: float(c["w"]) / float(c["xi0"]), r"$w / \xi_0$"),
    "noise": ("noise", r"Noise level $\eta$ in %", lambda c: 100 * float(c["noise"]), r"$\eta$"),
    "delta": ("prior", r"Prior precision factor $\delta$", lambda c: float(c["delta"]), r"$\delta$"),
}

# The quantities of each study, following the experiment plan.
STUDY_QUANTITIES = {
    "g": ["potential_error", "map", "bias", "rmse", "std", "bias_over_std", "correlation", "response"],
    "w": ["potential_error", "bias_A", "bias_w", "std", "correlation", "bias_S"],
    "noise": ["potential_error", "bias", "std", "bias_over_std"],
    "delta": ["potential_error", "bias", "std"],
}


def quantity(name, j, stats, truth):
    """Return the value, the error bar or None, the axis label and the title of one quantity."""
    if name == "potential_error":
        return (stats["rel_L2_mean"], stats["rel_L2_std"], r"$\|q_{\mathrm{MAP}} - q\|_{L^2} / \|q\|_{L^2}$",
                r"Relative error of the perturbation $q = V - V_0$")
    if name == "map":
        return (stats["mean"][j], stats["laplace_std"][j], f"MAP estimate of {LABELS[j]}",
                f"MAP estimate of the {NAMES[j]} {LABELS[j]}")
    if name == "bias":
        return (stats["bias"][j] / truth[j], stats["std"][j] / truth[j], f"Relative bias of {LABELS[j]}",
                f"Relative bias of the {NAMES[j]} {LABELS[j]}")
    if name == "rmse":
        return (stats["rmse"][j] / truth[j], None, f"Relative RMSE of {LABELS[j]}",
                f"Relative RMSE of the {NAMES[j]} {LABELS[j]}")
    if name == "std":
        return (stats["laplace_std"][j] / truth[j], None, f"Posterior std of {LABELS[j]} / true value",
                f"Relative posterior standard deviation of {LABELS[j]}")
    if name == "bias_over_std":
        return (stats["bias_over_std"][j], None, f"|Bias| / posterior std of {LABELS[j]}",
                f"Absolute bias of {LABELS[j]} relative to its posterior standard deviation")
    if name == "correlation":
        return (stats["corr_A_w_mean"], stats["corr_A_w_std"], "Correlation of $A$ and $w$",
                "Posterior correlation of the amplitude and width")
    if name == "bias_S":
        return (stats["rel_S_mean"], stats["rel_S_std"], r"Relative error of $S = \sqrt{2\pi} A w$",
                r"Relative error of the integrated strength $S = \sqrt{2\pi} A w$")
    raise ValueError(name)


def expand(names):
    """Expand quantities that exist per parameter into one figure each."""
    for name in names:
        if name in ("map", "bias", "rmse", "std", "bias_over_std"):
            yield from ((name, j) for j in range(len(PARAMETERS)))
        elif name in ("bias_A", "bias_w"):
            yield "bias", KEYS.index(name[5:])
        else:
            yield name, None


def load_study(all_results, study):
    """Return the saved cases of one study sorted by the varied setting, that setting, and the statistics."""
    cases = study_cases(all_results, study)
    xs = np.array([STUDY_AXES[study][2](case) for case in cases])
    order = np.argsort(xs)
    cases = [cases[i] for i in order]
    return cases, xs[order], {model: [statistics(case, model) for case in cases] for model in MODELS}


def draw_study_quantity(ax, cases, xs, stats, name, j, lw=1.5, ms=5.0):
    """Draw one quantity of a study against the varied setting on a log axis, without title or legend.

    Return the title of the quantity and a note on what the points and error bars are.
    """
    count = int(cases[0]["GP_theta_map"].shape[0])
    if name == "response":
        ax.plot(xs, [float(case["response_max"]) for case in cases], color=INK, marker="o", lw=0.93 * lw, ms=ms,
                label="Largest change of a reading")
        ax.plot(xs, [float(case["response_rms"]) for case in cases], color=INK, marker="s", ls="--", lw=0.93 * lw,
                ms=ms, label="Root mean square change")
        ax.axhline(1, color=MUTED, ls=":", lw=0.67 * lw, label="One noise standard deviation")
        ax.set(ylabel="Change / noise standard deviation", yscale="log")
        title = "Change of the noise-free readings caused by the bump"
        note = "readings with the bump minus readings without it"
    else:
        has_bars = False
        for model in MODELS:
            points = [quantity(name, j, s, case["theta_true"]) for s, case in zip(stats[model], cases)]
            x = xs * (1.03 if model == "TF" else 1 / 1.03)
            errors = [p[1] for p in points]
            has_bars |= errors[0] is not None
            ax.errorbar(x, [p[0] for p in points], yerr=None if errors[0] is None else errors,
                        color=COLORS[model], marker="o", ls=STYLES[model], lw=lw, ms=ms, capsize=0.4 * ms,
                        label=model)
        ax.set_ylabel(points[0][2])
        title = points[0][3]
        if name in ("bias", "bias_S", "correlation"):
            ax.axhline(0, color=INK, lw=0.6 * lw)
        if name == "bias_over_std":
            ax.axhline(1, color=INK, ls="--", lw=0.6 * lw, label="|bias| = posterior std")
        note = f"mean over {count} noise realisations" + (" ± empirical standard deviation" if has_bars else "")
        if name == "map":
            # The truth and the prior are the same for every case of a study that draws this figure.
            ax.axhline(cases[0]["theta_true"][j], color=INK, ls="--", lw=0.73 * lw, label="Truth")
            ax.axhline(cases[0]["prior_mean"][j], color=MUTED, ls=":", lw=0.87 * lw, label="Prior mean")
            note = f"mean MAP over {count} noise realisations ± mean posterior standard deviation"
        if name in ("potential_error", "rmse", "std"):
            ax.set_ylim(0, None)
    ax.set_xscale("log")
    ax.set_xticks(xs, labels=[f"{x:.3g}" for x in xs])
    ax.minorticks_off()
    ax.grid(axis="y")
    return title, note


def plot_study(all_results, study):
    """Draw each quantity of one study against the varied setting, one figure per quantity."""
    cases, xs, stats = load_study(all_results, study)
    if len(cases) < 2:
        return
    folder_name, xlabel, _, against = STUDY_AXES[study]
    folder = FIGURES_DIR / folder_name
    for name, j in expand(STUDY_QUANTITIES[study]):
        fig, ax = new_figure()
        title, note = draw_study_quantity(ax, cases, xs, stats, name, j)
        ax.set(title=f"{title} against {against}\n{note}", xlabel=xlabel)
        ax.legend()
        save(fig, folder, name if j is None else f"{name}_{KEYS[j]}")
    print(f"Saved the {study} study figures in {folder}", flush=True)


##########################################################   Tables  #########################################################

def write_runs(all_results):
    """Save one row per case, model and noise realisation to results/bump/runs.csv."""
    columns = ["case", "model", "seed", "g", "sigma", "noise", "delta", "mu0", "xi0", "true_A", "true_x0", "true_w",
               "map_A", "map_x0", "map_w", "std_A", "std_x0", "std_w", "ci_low_A", "ci_high_A", "ci_low_x0",
               "ci_high_x0", "ci_low_w", "ci_high_w", "corr_A_x0", "corr_A_w", "corr_x0_w",
               "cov_AA", "cov_Ax0", "cov_Aw", "cov_x0x0", "cov_x0w", "cov_ww", "potential_error", "S_true", "S_map",
               "chi2", "iterations", "final_step_norm", "status", "seconds"]
    rows = []
    for name, results in all_results.items():
        t = results["theta_true"]
        for model in MODELS:
            for r, seed in enumerate(results["seeds"]):
                cov, corr = results[f"{model}_cov"][r], results[f"{model}_corr"][r]
                rows.append([name, model, int(seed), *(float(results[k]) for k in ("g", "sigma", "noise", "delta",
                                                                                     "mu0", "xi0")),
                             *t, *results[f"{model}_theta_map"][r], *results[f"{model}_std"][r],
                             *results[f"{model}_interval"][r].ravel(), corr[0, 1], corr[0, 2], corr[1, 2],
                             cov[0, 0], cov[0, 1], cov[0, 2], cov[1, 1], cov[1, 2], cov[2, 2],
                             results[f"{model}_rel_L2"][r], strength(t), results[f"{model}_S_map"][r],
                             results[f"{model}_chi2"][r], int(results[f"{model}_iterations"][r]),
                             results[f"{model}_step_norm"][r], str(results[f"{model}_status"][r]),
                             results[f"{model}_seconds"][r]])
    write_csv(RESULTS_DIR / "runs.csv", columns, rows)


def write_summary(all_results):
    """Print one row per case and model and save the statistics over the realisations to results/bump/summary.csv."""
    columns = ["case", "model", "g", "true_A", "w", "sigma", "noise", "delta", "mu0", "xi0", "w_over_xi0",
               "response_max", "converged", "failed",
               "mean_map_A", "mean_map_x0", "mean_map_w", "bias_A", "bias_x0", "bias_w", "rmse_A", "rmse_x0", "rmse_w",
               "emp_std_A", "emp_std_x0", "emp_std_w", "mean_post_std_A", "mean_post_std_x0", "mean_post_std_w",
               "bias_over_std_A", "bias_over_std_x0", "bias_over_std_w", "mean_corr_A_w",
               "mean_potential_error", "mean_rel_error_S", "mean_chi2", "mean_seconds"]
    rows = []
    for name, results in all_results.items():
        for model in MODELS:
            s = statistics(results, model)
            ok = results[f"{model}_status"] == "converged"
            rows.append([name, model, float(results["g"]), results["theta_true"][0],
                         *(float(results[k]) for k in ("w", "sigma", "noise", "delta", "mu0", "xi0")),
                         float(results["w"]) / float(results["xi0"]), float(results["response_max"]),
                         s["successes"], s["failures"], *s["mean"], *s["bias"], *s["rmse"], *s["std"],
                         *s["laplace_std"], *s["bias_over_std"], s["corr_A_w_mean"], s["rel_L2_mean"],
                         s["rel_S_mean"], s["chi2"], results[f"{model}_seconds"][ok].mean()])
    write_csv(RESULTS_DIR / "summary.csv", columns, rows)
    print(f"\n{'Case':<12}{'Model':<6}{'Pot. error':>11}{'Rel. bias A':>13}{'Bias x0':>14}{'Rel. bias w':>13}"
          f"{'Post. std A/x0/w (rel.)':>26}{'corr A-w':>10}{'chi2':>7}{'Failed':>8}")
    for row in rows:
        v = dict(zip(columns, row))
        print(f"{v['case']:<12}{v['model']:<6}{v['mean_potential_error']:11.3f}"
              f"{v['bias_A'] / v['true_A']:+13.3f}{v['bias_x0']:+14.3f}{v['bias_w'] / v['w']:+13.3f}"
              f"{f'{v['mean_post_std_A'] / v['true_A']:.3f}/{v['mean_post_std_x0']:.3f}/{v['mean_post_std_w'] / v['w']:.3f}':>26}"
              f"{v['mean_corr_A_w']:+10.2f}{v['mean_chi2']:7.3f}{v['failed']:8d}")


def write_csv(path, columns, rows):
    with open(path, "w") as file:
        file.write(",".join(columns) + "\n")
        for row in rows:
            file.write(",".join(f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
                                for value in row) + "\n")
    print(f"Saved {path}")


STUDY_COLUMNS = {"g": ("$g$", "g"), "w": ("$w_{\\mathrm{true}}$", "w"), "noise": ("$\\eta$", "noise"),
                 "delta": ("$\\delta$", "delta")}


def write_map_tables(all_results):
    """Write a LaTeX table per study with the truth and the MAP estimates with one Laplace std.

    The estimates are those of the representative noise realisation of each case.
    """
    for study, (column, key) in STUDY_COLUMNS.items():
        cases = study_cases(all_results, study)
        if len(cases) < 2:
            continue
        cases.sort(key=lambda results: float(results[key]))
        lines = [r"\begin{tabular}{llccc}", r"  \toprule", f"  {column} & Model & $A$ & $x_0$ & $w$ \\\\",
                 r"  \midrule"]
        for k, results in enumerate(cases):
            rep = int(results["representative"])
            value = f"{100 * float(results[key]):g}\\,\\%" if key == "noise" else f"{float(results[key]):g}"
            truth = results["theta_true"]
            lines.append(f"  {value} & Truth & ${truth[0]:.4g}$ & ${truth[1]:g}$ & ${truth[2]:g}$ \\\\")
            for model in MODELS:
                entries = " & ".join(f"${results[f'{model}_theta_map'][rep, j]:.3f}\\pm{results[f'{model}_std'][rep, j]:.3f}$"
                                     for j in range(len(PARAMETERS)))
                lines.append(f"  & {model} & {entries} \\\\")
            if k < len(cases) - 1:
                lines.append(r"  \midrule")
        lines += [r"  \bottomrule", r"\end{tabular}"]
        path = RESULTS_DIR / f"map_table_{study}.tex"
        path.write_text("\n".join(lines) + "\n")
        print(f"Saved {path}")


def plot_summary():
    all_results = load_results()
    if not all_results:
        print("No results in results/bump. Run python inverse_bump.py first.")
        return
    write_runs(all_results)
    write_summary(all_results)
    write_map_tables(all_results)
    for study in STUDIES:
        plot_study(all_results, study)


##########################################################   Figures for the report  #########################################################

# The report uses the SIAM template siamonline250211.cls: the text is 6.151 inches wide and the body font
# is 10 pt. A figure drawn at this width and included with width=\textwidth prints its fonts at these sizes.
PAPER_WIDTH = 6.151
PAPER_STYLE = {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
               "legend.fontsize": 8, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlepad": 3}


def legend_key(kind, color=MUTED, ls="-"):
    """Return a legend handle drawn in a neutral colour, for a mark that both models share."""
    if kind == "line":
        return Line2D([], [], color=color, ls=ls, lw=1.4)
    if kind == "dot":
        return Line2D([], [], color=color, marker="o", ms=3.5, ls="none", alpha=0.6, markeredgewidth=0)
    return matplotlib.patches.Patch(color=color, alpha=0.3, lw=0)


def plot_paper_baseline(results):
    """The baseline in one figure without titles: perturbation, observations and the posterior.

    The top row holds (a) the perturbation, (b) the observations and (c) the joint posterior of A and w,
    the bottom row (d)-(f) the marginal posteriors of A, x0 and w. The models are named once, in a legend
    above the panels, and the caption explains the remaining marks.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplot_mosaic("abc;def", figsize=(PAPER_WIDTH, 4.3), layout="constrained")
        draw_perturbation(axes["a"], results, lw=1.4)
        draw_observations(axes["b"], results, lw=1.2, marker_size=5)
        draw_joint(axes["c"], results, 0, 2, lw=1.4, truth_lw=0.9, marker_size=1.5)
        for j, letter in enumerate("def"):
            draw_marginal(axes[letter], results, j, lw=1.4)
            if j:
                axes[letter].set_ylabel("")

        # Panels (a) and (c)-(f) have no empty corner, so the caption says what their lines, dots and
        # shading are: MAP and 95% band in (a), MCMC samples and Laplace 95% region in (c), Laplace
        # density and MCMC histogram in (d)-(f). The legend of (b) sits inside the cloud below its top,
        # where there is no data.
        axes["b"].legend([legend_key("dot", INK), legend_key("line", INK)], ["Noisy", "Noise-free"],
                         loc="lower center", handlelength=1.2)

        models = [legend_key("line", COLORS[model], STYLES[model]) for model in MODELS]
        fig.legend(models + [legend_key("line", INK, "--")], [*MODELS, "Truth"], loc="outside upper center",
                   ncols=len(MODELS) + 1, handlelength=2.5)
        for letter, ax in axes.items():
            ax.set_title(f"({letter})", loc="left")
        save(fig, FIGURES_DIR / "paper", f"{results['name']}_reconstruction")
    print(f"Saved {FIGURES_DIR / 'paper' / str(results['name'])}_reconstruction.pdf and .png", flush=True)



def plot_paper_g(all_results):
    """The interaction-strength study in one figure without titles.

    The top row holds (a) the change of the readings caused by the bump and (b) the relative error of
    the reconstructed perturbation, the bottom row (c)-(e) the MAP estimates of A, x0 and w. The error
    bars in (b) are the spread over the noise realisations, those in (c)-(e) the posterior standard
    deviation averaged over them; the caption must say so.
    """
    cases, xs, stats = load_study(all_results, "g")
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplot_mosaic("aaabbb;ccddee", figsize=(PAPER_WIDTH, 4.1), layout="constrained")
        draw_study_quantity(axes["a"], cases, xs, stats, "response", None, lw=1.2, ms=3.5)
        draw_study_quantity(axes["b"], cases, xs, stats, "potential_error", None, lw=1.2, ms=3.5)
        for j, letter in enumerate("cde"):
            draw_study_quantity(axes[letter], cases, xs, stats, "map", j, lw=1.2, ms=3.5)
            axes[letter].set_ylabel(LABELS[j])
        axes["a"].set_ylabel(r"Change $/\ \sigma_e$")
        axes["b"].set_ylabel(r"Relative $L^2$ error")
        for letter, ax in axes.items():
            ax.set_xlabel("Interaction strength $g$")
            ax.set_title(f"({letter})", loc="left")

        # The narrow bottom panels have no room for six labels, so they label the decades of g only,
        # with unlabelled ticks at the other values.
        decade = np.isclose(np.log10(xs / xs[0]) % 1, 0) | np.isclose(np.log10(xs / xs[0]) % 1, 1)
        for letter in "cde":
            axes[letter].set_xticks(xs, labels=[f"{x:.3g}" if keep else "" for x, keep in zip(xs, decade)])

        # Panel (a) shows no model, so it keeps its own legend, in the lower left below the curves.
        handles, _ = axes["a"].get_legend_handles_labels()
        axes["a"].set_ylim(0.01, 4)
        axes["a"].legend(handles, ["Largest change", "RMS change", r"$\sigma_e$"], loc="lower left")
        models = [Line2D([], [], color=COLORS[model], ls=STYLES[model], marker="o", ms=3.5, lw=1.2)
                  for model in MODELS]
        references = [legend_key("line", INK, "--"), Line2D([], [], color=MUTED, ls=":", lw=1.3)]
        fig.legend(models + references, [*MODELS, "Truth", "Prior mean"], loc="outside upper center",
                   ncols=len(MODELS) + 2, handlelength=2.5)
        save(fig, FIGURES_DIR / "paper", "interaction_strength")
    print(f"Saved {FIGURES_DIR / 'paper' / 'interaction_strength'}.pdf and .png", flush=True)


def plot_paper_width(all_results):
    """The width study in one figure without titles.

    The top row holds (a) the relative error of the reconstructed perturbation and (b) the posterior
    correlation of A and w against w / xi0, both means over the realisations with their spread. The
    bottom row (c)-(e) shows the reconstructed perturbation for w = 0.1, 0.2 and 0.8 (first realisation).
    """
    cases, xs, stats = load_study(all_results, "w")
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplot_mosaic("aaabbb;ccddee", figsize=(PAPER_WIDTH, 4.1), layout="constrained")
        draw_study_quantity(axes["a"], cases, xs, stats, "potential_error", None, lw=1.2, ms=3.5)
        draw_study_quantity(axes["b"], cases, xs, stats, "correlation", None, lw=1.2, ms=3.5)
        axes["a"].set_ylabel(r"Relative $L^2$ error")
        axes["b"].set_ylabel(r"Correlation of $A$ and $w$")
        for letter in "ab":
            axes[letter].set_xlabel(r"Width ratio $w / \xi_0$")

        for letter, name in zip("cde", ("w0.1", "w0.2", "w0.8")):
            results = all_results[name]
            draw_perturbation(axes[letter], results, lw=1.4)
            axes[letter].set_title(rf"$w = {float(results['w']):g}$", loc="right", fontweight="normal")
            if letter != "c":
                axes[letter].set_ylabel("")
        for letter, ax in axes.items():
            ax.set_title(f"({letter})", loc="left")

        models = [Line2D([], [], color=COLORS[model], ls=STYLES[model], marker="o", ms=3.5, lw=1.2)
                  for model in MODELS]
        fig.legend(models + [legend_key("line", INK, "--")], [*MODELS, "Truth"], loc="outside upper center",
                   ncols=len(MODELS) + 1, handlelength=2.5)
        save(fig, FIGURES_DIR / "paper", "width")
    print(f"Saved {FIGURES_DIR / 'paper' / 'width'}.pdf and .png", flush=True)


def plot_paper_noise_prior(all_results):
    """The noise and prior studies in one 2 x 2 figure without titles.

    (a) relative error of the perturbation and (b) |bias| / posterior std of A against the noise level;
    (c) relative error of the perturbation and (d) relative posterior std of A against the prior precision.
    """
    noise, prior_study = load_study(all_results, "noise"), load_study(all_results, "delta")
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplot_mosaic("ab;cd", figsize=(PAPER_WIDTH, 3.9), layout="constrained")
        draw_study_quantity(axes["a"], *noise, "potential_error", None, lw=1.2, ms=3.5)
        draw_study_quantity(axes["b"], *noise, "bias_over_std", 0, lw=1.2, ms=3.5)
        draw_study_quantity(axes["c"], *prior_study, "potential_error", None, lw=1.2, ms=3.5)
        draw_study_quantity(axes["d"], *prior_study, "std", 0, lw=1.2, ms=3.5)
        for letter in "ac":
            axes[letter].set_ylabel(r"Relative $L^2$ error")
        axes["b"].set_ylabel(r"$|\mathrm{bias}|$ / posterior std of $A$")
        axes["d"].set_ylabel(r"Posterior std of $A$ / true $A$")
        for letter in "ab":
            axes[letter].set_xlabel(r"Noise level $\eta$ (%)")
        for letter in "cd":
            axes[letter].set_xlabel(r"Prior precision factor $\delta$")
        for letter, ax in axes.items():
            ax.set_title(f"({letter})", loc="left")

        models = [Line2D([], [], color=COLORS[model], ls=STYLES[model], marker="o", ms=3.5, lw=1.2)
                  for model in MODELS]
        reference = Line2D([], [], color=INK, ls="--", lw=0.72)
        fig.legend(models + [reference], [*MODELS, r"$|\mathrm{bias}|$ = posterior std"],
                   loc="outside upper center", ncols=len(MODELS) + 1, handlelength=2.5)
        save(fig, FIGURES_DIR / "paper", "noise_prior")
    print(f"Saved {FIGURES_DIR / 'paper' / 'noise_prior'}.pdf and .png", flush=True)


def plot_paper():
    """Draw the four figures of the report. They need the results of every case."""
    all_results = load_results()
    missing = [name for name in CASES if name not in all_results]
    if missing:
        print(f"The report figures need every case; missing in {RESULTS_DIR}: {', '.join(missing)}")
        return
    plot_paper_baseline(all_results["baseline"])
    plot_paper_g(all_results)
    plot_paper_width(all_results)
    plot_paper_noise_prior(all_results)


if __name__ == "__main__":
    all_results = load_results()
    for name in sys.argv[1:] or [*all_results, "summary", "paper"]:
        if name == "summary":
            plot_summary()
        elif name == "paper":
            plot_paper()
        elif name in all_results:
            plot_case(all_results[name])
        else:
            print(f"No results for {name} in {RESULTS_DIR}. Run python inverse_bump.py {name} first.")
