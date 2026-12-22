"""Tests of the checks of a posterior with simulated events: ranks and expected coverage against known answers."""

import math

import numpy as np
import pytest
import torch

from helpers import KS_LIMIT, assert_binomial, ks_distance
from prob_reco_sbi.npe import (
    AutoregressiveFlow,
    density_ranks,
    energy_posterior,
    expected_coverage,
    posterior_ranks,
)

LEVELS = np.array([0.5, 0.68, 0.95])
#: Half-widths of the central intervals of a standard normal at LEVELS, in standard deviations.
Z = math.sqrt(2) * torch.erfinv(torch.as_tensor(LEVELS)).numpy()


def normal_cdf(z):
    return 0.5 * (1 + torch.erf(torch.as_tensor(z) / math.sqrt(2)).numpy())


def test_rank_is_the_fraction_of_samples_below_the_truth():
    samples = np.stack([np.arange(10.0), -np.arange(10.0)], -1)[:, None]  # [10 samples, 1 event, 2 parameters]
    np.testing.assert_allclose(posterior_ranks(samples, [[3.5, -3.5]]), [[0.4, 0.6]])


def test_ranks_refuse_samples_of_another_shape():
    with pytest.raises(ValueError, match="samples must have the shape"):
        posterior_ranks(np.zeros((10, 3)), np.zeros((5, 3)))


def test_ranks_of_the_exact_energy_posterior_are_uniform():
    """The setting of N1: a flat prior, Q ~ Poisson(Y kappa E) and the exact posterior of every Q."""
    rng = np.random.default_rng(1)
    kappa, n_events = 0.3, 1000
    energy = rng.uniform(0.5, 5.0, n_events)
    charge = rng.poisson(1000 * kappa * energy)
    grid = np.linspace(0.5, 5.0, 2001)
    samples = np.empty((500, n_events, 1))
    for i, q in enumerate(charge):  # inverse-CDF sampling of the exact density on a grid
        cdf = np.cumsum(energy_posterior(int(q), kappa).pdf(grid))
        samples[:, i, 0] = np.interp(rng.random(500), cdf / cdf[-1], grid)
    ranks = posterior_ranks(samples, energy[:, None])[:, 0]
    assert ks_distance(ranks, lambda u: u) < KS_LIMIT


@pytest.mark.parametrize("factor", [0.5, 1.0, 2.0])
def test_coverage_of_a_gaussian_posterior_of_the_wrong_width(factor):
    """The posterior mean scatters around the truth 0 with sigma 1, the reported width is ``factor``.

    The interval m +- z factor then holds the truth with the probability P(|m| <= z factor) = 2 Phi(z factor) - 1.
    """
    rng = np.random.default_rng(2)
    n_events = 4000
    samples = rng.normal(0, 1, (1, n_events, 1)) + factor * rng.normal(0, 1, (2000, n_events, 1))
    coverage = expected_coverage(posterior_ranks(samples, np.zeros((n_events, 1))), LEVELS)
    assert coverage.shape == (3, 1)
    for measured, expected in zip(coverage[:, 0], 2 * normal_cdf(Z * factor) - 1, strict=True):
        assert_binomial(measured * n_events, n_events, expected)


def test_density_rank_is_the_probability_inside_the_density_contour():
    """An untrained flow is a standard normal: in two dimensions the radius r holds the probability 1 - exp(-r^2/2)."""
    model = AutoregressiveFlow(obs_dim=1, theta_dim=2, unbounded=False)
    radius = torch.tensor([0.0, 0.5, 1.0, 1.5, 3.0])
    theta, x = torch.stack([radius, torch.zeros(5)], -1), torch.zeros(5, 1)
    n = 20_000
    ranks = density_ranks(model, theta, x, model.sample(x, n, seed=3))
    assert ranks[0] == 0  # the truth at the maximum of the density
    for measured, expected in zip(ranks[1:], 1 - np.exp(-(radius[1:].numpy() ** 2) / 2), strict=True):
        assert_binomial(measured * n, n, expected)
