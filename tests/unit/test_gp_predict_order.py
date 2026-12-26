"""gp_predict_in_chunks must not depend on the order of the prediction points."""

import numpy as np
import pytest

from allesfitter.computer import gp_predict_in_chunks


@pytest.mark.parametrize("chunk_size", [7, 5000])
def test_prediction_matches_dense_gp_for_unsorted_points(chunk_size):
    celerite = pytest.importorskip("celerite")
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 1, 60))
    y = np.sin(6 * x) + rng.normal(0, 0.1, x.size)
    kernel = celerite.terms.Matern32Term(log_sigma=0.0, log_rho=-1.0)
    gp = celerite.GP(kernel)
    gp.compute(x, yerr=0.1)
    x_new = rng.permutation(np.concatenate([x[:20], rng.uniform(0, 1, 20)]))

    mu, var = gp_predict_in_chunks(gp, y, x_new, chunk_size=chunk_size)

    cov = kernel.get_value(x[:, None] - x[None, :]) + 0.1**2 * np.eye(x.size)
    cross = kernel.get_value(x_new[:, None] - x[None, :])
    np.testing.assert_allclose(mu, cross @ np.linalg.solve(cov, y), atol=1e-6)
    expected_var = kernel.get_value(0.0) - np.sum(cross * np.linalg.solve(cov, cross.T).T, axis=1)
    np.testing.assert_allclose(var, expected_var, atol=1e-6)
