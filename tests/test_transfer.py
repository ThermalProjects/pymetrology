import math

import numpy as np
import pytest

from pymetrology import transfer_offset


def _ar1(n, phi, sigma, rng):
    e = rng.normal(0, sigma, n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_recovers_offset_median_and_mean():
    rng = np.random.default_rng(1)
    ref = 20 + 0.01 * rng.normal(size=5000)
    dev = ref - 1.3 + 0.05 * rng.normal(size=5000)
    for est in ("median", "mean"):
        r = transfer_offset(ref, dev, u_reference=0.1, estimator=est)
        assert abs(r.offset - 1.3) < 0.01
        assert r.n == 5000


def test_reference_uncertainty_dominates_and_adds_in_quadrature():
    rng = np.random.default_rng(2)
    ref = np.full(2000, 15.0)
    dev = ref - 1.0 + 0.02 * rng.normal(size=2000)
    r = transfer_offset(ref, dev, u_reference=0.12, resolution=0.01, estimator="mean")
    rows = {row.name: row for row in r.budget.rows}
    expected = math.sqrt(rows["d_obs"].u**2 + 0.12**2 + (0.01 / 2 / math.sqrt(3))**2)
    assert r.u == pytest.approx(expected)
    assert rows["delta_ref"].variance_share > 0.99


def test_median_type_a_factor():
    rng = np.random.default_rng(3)
    d = rng.normal(0, 1, 4000)
    rm = transfer_offset(d, np.zeros_like(d), 0.0, estimator="median")
    ra = transfer_offset(d, np.zeros_like(d), 0.0, estimator="mean")
    assert rm.u / ra.u == pytest.approx(math.sqrt(math.pi / 2))


def test_autocorrelation_inflates_type_a():
    rng = np.random.default_rng(4)
    white = rng.normal(0, 1, 5000)
    corr = _ar1(5000, 0.9, 1.0, rng)
    corr *= white.std() / corr.std()
    rw = transfer_offset(white, np.zeros(5000), 0.0, estimator="mean")
    rc = transfer_offset(corr, np.zeros(5000), 0.0, estimator="mean")
    assert rc.n_eff < 0.2 * rw.n_eff
    assert rc.u > 3 * rw.u


def test_type_a_coverage_with_correlated_noise():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(400):
        d = 1.0 + _ar1(1000, 0.8, 0.1, rng)
        r = transfer_offset(d, np.zeros(1000), 0.0, estimator="mean")
        k, U = r.expanded()
        hits += abs(r.offset - 1.0) <= U
    assert 0.90 <= hits / 400 <= 0.99


def test_input_validation():
    with pytest.raises(ValueError):
        transfer_offset([1, 2], [1, 2], 0.1)
    with pytest.raises(ValueError):
        transfer_offset([1, 2, 3], [1, 2], 0.1)
    with pytest.raises(ValueError):
        transfer_offset([1, 2, 3], [1, 2, 3], 0.1, estimator="mode")
