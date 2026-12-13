import math

import pytest

from pymetrology.evaluation import InputQuantity
from pymetrology.propagation import coverage_factor, propagate, welch_satterthwaite


def test_linear_model_exact():
    a = InputQuantity("a", 2.0, 0.3, dof=10)
    b = InputQuantity("b", 5.0, 0.4, dof=20)
    r = propagate(lambda a, b: 3 * a - 2 * b, [a, b])
    assert r.value == pytest.approx(-4.0)
    assert r.uc == pytest.approx(math.hypot(0.9, 0.8), rel=1e-9)
    assert [row.sensitivity for row in r.rows] == pytest.approx([3.0, -2.0], rel=1e-9)


def test_product_model_matches_relative_uncertainty_rule():
    # y = x1 * x2: (u_c/y)^2 = (u1/x1)^2 + (u2/x2)^2 (GUM 5.1.6)
    x1 = InputQuantity("V", 10.0, 0.05)
    x2 = InputQuantity("I", 2.0, 0.01)
    r = propagate(lambda v, i: v * i, [x1, x2])
    rel = math.hypot(0.05 / 10.0, 0.01 / 2.0)
    assert r.uc / r.value == pytest.approx(rel, rel=1e-9)


def test_analytical_sensitivities_override_numeric():
    x = InputQuantity("x", 1.0, 0.1)
    r = propagate(lambda x: x**2, [x], sensitivities={"x": 2.0})
    assert r.rows[0].sensitivity == 2.0
    assert r.uc == pytest.approx(0.2)


def test_variance_shares_sum_to_one():
    xs = [InputQuantity(f"x{i}", 1.0, 0.1 * (i + 1)) for i in range(3)]
    r = propagate(lambda a, b, c: a + b + c, xs)
    assert sum(row.variance_share for row in r.rows) == pytest.approx(1.0)


def test_welch_satterthwaite_single_and_infinite():
    assert welch_satterthwaite([2.0], [7]) == pytest.approx(7.0)
    assert math.isinf(welch_satterthwaite([1.0, 2.0], [math.inf, math.inf]))


def test_coverage_factor_values():
    # GUM Table G.2
    assert coverage_factor(16) == pytest.approx(2.12, abs=0.005)
    assert coverage_factor(math.inf) == pytest.approx(1.96, abs=0.005)
    assert coverage_factor(math.inf, 0.9545) == pytest.approx(2.00, abs=0.005)


def test_duplicate_or_unknown_names_rejected():
    x = InputQuantity("x", 1.0, 0.1)
    with pytest.raises(ValueError):
        propagate(lambda a, b: a + b, [x, x])
    with pytest.raises(ValueError):
        propagate(lambda a: a, [x], sensitivities={"y": 1.0})


def test_numeric_sensitivity_nonlinear_model():
    # d/dx exp(x) at x = 1 is e, even with a large u(x)
    x = InputQuantity("x", 1.0, 0.5)
    r = propagate(lambda x: math.exp(x), [x])
    assert r.rows[0].sensitivity == pytest.approx(math.e, rel=1e-5)
