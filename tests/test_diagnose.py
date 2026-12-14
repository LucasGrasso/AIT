"""The diagnostics' stopping indices, against cases with known answers."""

import numpy as np

from experiments.reveal.diagnose import first_from, first_reaching, pstar_median


def test_first_from_and_first_reaching():
    mask = np.array([[0, 1, 0, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], bool)
    np.testing.assert_array_equal(first_from(mask), [3, 0, 4])
    values = np.array([[0.1, 0.4, 0.6, 0.9], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(first_reaching(values, 0.5), [2, 3])


def test_pstar_is_tau_plus_exponential_median():
    """A loss that is high before tau and 0 after: p* is the prior conditioned
    on t > tau, so its median is tau + log 2 / r (if that is before t_max)."""
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, 0.001), 10)
    tau = np.array([0.1, 0.3, 0.5])
    loss = np.where(grid[None, :] < tau[:, None], 5.0, 0.0)
    for r in (4.0, 8.0, 16.0):
        got = grid[pstar_median(loss, grid, r, beta=0.01)]
        np.testing.assert_allclose(got, tau + np.log(2) / r, atol=3e-3)
