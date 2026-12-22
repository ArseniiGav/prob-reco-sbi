"""Is a posterior honest? Checks that need only simulated events, whose true parameters are known.

The true parameters of a simulated event are one more draw from the exact posterior of its observations: the simulator
drew ``theta`` from the prior, then ``x`` for that ``theta``. If the samples of a model come from the same
distribution, the truth has no special place among them. Two consequences can be counted over many events:

* the *rank* of the truth, the fraction of samples below it, is uniform in [0, 1] (simulation-based calibration);
* a region that holds 68 % of the samples holds the truth in 68 % of the events, and the same at every other level
  (expected coverage).

:func:`posterior_ranks` gives the ranks parameter by parameter and :func:`expected_coverage` the coverage of the
central intervals. :func:`density_ranks` does the same for all parameters at once, with the highest-density regions.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import ArrayLike

from .flow import SAMPLE_CHUNK, PosteriorEstimator

__all__ = ["density_ranks", "expected_coverage", "posterior_ranks"]


def posterior_ranks(samples: ArrayLike, theta: ArrayLike) -> np.ndarray:
    """Fraction of the posterior samples below the true value, for every event and parameter.

    Parameters
    ----------
    samples
        Posterior samples, shape ``[n, events, parameters]`` (as returned by ``flow.sample(x, n)``).
    theta
        True parameters, shape ``[events, parameters]``.

    Returns
    -------
    numpy.ndarray
        Ranks between 0 (all samples above the truth) and 1 (all below), shape ``[events, parameters]``. For an exact
        posterior they are uniform.

    Examples
    --------
    Ten samples of one parameter of one event, four of them below the truth:

    >>> posterior_ranks(np.arange(10.0).reshape(10, 1, 1), [[3.5]])
    array([[0.4]])
    """
    s, t = np.asarray(samples), np.asarray(theta)
    if s.shape[1:] != t.shape:
        raise ValueError(f"samples must have the shape [n, *theta.shape], got {s.shape} for theta of {t.shape}")
    return np.asarray((s < t).mean(axis=0), dtype=np.float64)


def expected_coverage(ranks: ArrayLike, levels: ArrayLike) -> np.ndarray:
    """Fraction of the events whose central interval holds the truth, at every credible level.

    The central interval of level 0.68 leaves out 16 % of the samples on each side. It holds the truth when the rank
    of the truth is between 0.16 and 0.84, that is when ``|2 rank - 1| <= 0.68``.

    Parameters
    ----------
    ranks
        Ranks of the truth, shape ``[events, ...]`` (see :func:`posterior_ranks`).
    levels
        Credible levels between 0 and 1, shape ``[levels]`` or a single number.

    Returns
    -------
    numpy.ndarray
        Coverage of shape ``[levels, ...]``. For an exact posterior it equals the level.

    Examples
    --------
    >>> expected_coverage([0.05, 0.3, 0.5, 0.9], [0.5, 0.95])
    array([0.5, 1. ])
    """
    u, a = np.asarray(ranks, dtype=np.float64), np.atleast_1d(np.asarray(levels, dtype=np.float64))
    return np.stack([(np.abs(2 * u - 1) <= level).mean(axis=0) for level in a])


def density_ranks(
    model: PosteriorEstimator,
    theta: torch.Tensor | np.ndarray,
    x: torch.Tensor | np.ndarray,
    samples: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Fraction of the posterior samples with a higher density than the truth, for every event.

    The highest-density region of level 0.68 is the smallest region that holds 68 % of the posterior, for all
    parameters together. It holds the truth when this fraction is at most 0.68, so the coverage at ``level`` is
    ``np.mean(density_ranks(...) <= level)``.

    Parameters
    ----------
    model
        The posterior model that made the samples; its ``log_prob`` is the density.
    theta
        True parameters, shape ``[events, parameters]``.
    x
        Observations, shape ``[events, obs_dim]``.
    samples
        Posterior samples, shape ``[n, events, parameters]``.

    Returns
    -------
    numpy.ndarray
        Fractions between 0 (the truth at the maximum) and 1, shape ``[events]``. For an exact posterior they are
        uniform.
    """
    s = torch.as_tensor(samples)
    per_chunk = max(1, SAMPLE_CHUNK // max(s.shape[1], 1))
    with torch.no_grad():
        at_truth = model.log_prob(theta, x)
        higher = [(model.log_prob(part, x) > at_truth).sum(0) for part in s.split(per_chunk)]
    return (torch.stack(higher).sum(0).double() / len(s)).cpu().numpy()
