"""Convergence diagnostics for Markov chains."""

import numpy as np


def effective_sample_size(chain):
    """Return the ESS from Geyer's initial positive sequence estimate of the integrated autocorrelation time."""
    n = chain.size
    centred = chain - chain.mean()
    spectrum = np.fft.rfft(centred, 2 * n)
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[:n] / n
    rho = autocovariance / autocovariance[0]
    # Sum the autocorrelations in pairs (rho_2k + rho_2k+1) up to the first pair that is not positive.
    pairs = rho[:n - n % 2].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    tau = -1 + 2 * pairs[:stop[0] if stop.size else pairs.size].sum()
    return n / tau


def gelman_rubin(chains):
    """Return the potential scale reduction R-hat per parameter for chains of shape (chains, samples, parameters)."""
    n = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean(axis=0)
    between = n * chains.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)
