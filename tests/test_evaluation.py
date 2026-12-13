import math

import numpy as np
import pytest

from pymetrology.evaluation import (
    InputQuantity,
    dof_from_relative_uncertainty,
    type_a,
    type_b_normal,
    type_b_rectangular,
    type_b_triangular,
    type_b_u_shaped,
)


def test_type_a_mean_std_of_mean_and_dof():
    q = [10.0, 10.2, 9.9, 10.1, 9.8]
    r = type_a(q, name="q")
    assert r.value == pytest.approx(10.0)
    assert r.u == pytest.approx(np.std(q, ddof=1) / math.sqrt(5))
    assert r.dof == 4


def test_type_a_autocorrelation_inflates_u():
    rng = np.random.default_rng(0)
    e = rng.normal(size=4000)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, e.size):
        x[i] = 0.9 * x[i - 1] + e[i]
    naive = type_a(x)
    corrected = type_a(x, correct_autocorrelation=True)
    assert corrected.u > 3 * naive.u
    assert corrected.dof < naive.dof


def test_type_a_rejects_single_value():
    with pytest.raises(ValueError):
        type_a([1.0])


@pytest.mark.parametrize("func, divisor", [
    (type_b_rectangular, math.sqrt(3)),
    (type_b_triangular, math.sqrt(6)),
    (type_b_u_shaped, math.sqrt(2)),
])
def test_type_b_distributions(func, divisor):
    r = func(0.6, value=1.0, name="a")
    assert r.u == pytest.approx(0.6 / divisor)
    assert r.value == 1.0
    assert math.isinf(r.dof)


def test_type_b_normal_from_certificate():
    # GUM H.1.3.1: U = 0.075 um with k = 3 gives u = 25 nm
    r = type_b_normal(75.0, 3.0, value=50_000_623.0, dof=18)
    assert r.u == pytest.approx(25.0)
    assert r.dof == 18


def test_dof_from_relative_uncertainty_gum_g42():
    # GUM G.4.2: 25 % relative reliability -> 8 degrees of freedom
    assert dof_from_relative_uncertainty(0.25) == pytest.approx(8.0)
    # GUM H.1.3.5 and H.1.3.6: 10 % -> 50, 50 % -> 2
    assert dof_from_relative_uncertainty(0.10) == pytest.approx(50.0)
    assert dof_from_relative_uncertainty(0.50) == pytest.approx(2.0)


def test_type_b_dof_and_relative_uncertainty_are_exclusive():
    with pytest.raises(ValueError):
        type_b_rectangular(1.0, dof=5, relative_uncertainty=0.1)


def test_input_quantity_validation():
    with pytest.raises(ValueError):
        InputQuantity("x", 1.0, -0.1)
    with pytest.raises(ValueError):
        InputQuantity("x", 1.0, 0.1, dof=0)
