"""Verification of the Monte Carlo method against JCGM 101:2008.

Examples 9.2.2 and 9.2.3 (additive model Y = X1 + X2 + X3 + X4, each input
with standard uncertainty 1): with normal inputs the 95 % probabilistically
symmetric coverage interval is [-3.92, 3.92]; with rectangular inputs it is
[-3.88, 3.88] (JCGM 101 Tables 2 and 3). Monte Carlo results are random, so
the tolerances allow for the sampling error with M = 10**6 and a fixed seed.
"""

import math

import numpy as np
import pytest
from scipy import stats

from pymetrology.evaluation import InputQuantity, type_a, type_b_rectangular
from pymetrology.montecarlo import (
    monte_carlo,
    numerical_tolerance,
    sample_input,
    validate_gum,
)
from pymetrology.propagation import propagate


def add4(a, b, c, d):
    return a + b + c + d


def test_jcgm101_9_2_2_normal_inputs():
    xs = [InputQuantity(f"X{i}", 0.0, 1.0) for i in range(4)]
    r = monte_carlo(add4, xs, rng=20081)
    assert r.value == pytest.approx(0.0, abs=0.01)
    assert r.u == pytest.approx(2.0, abs=0.01)
    assert r.low == pytest.approx(-3.92, abs=0.02)
    assert r.high == pytest.approx(3.92, abs=0.02)


def test_jcgm101_9_2_3_rectangular_inputs():
    xs = [type_b_rectangular(math.sqrt(3.0), name=f"X{i}") for i in range(4)]
    r = monte_carlo(add4, xs, rng=20082)
    assert r.u == pytest.approx(2.0, abs=0.01)
    assert r.low == pytest.approx(-3.88, abs=0.02)
    assert r.high == pytest.approx(3.88, abs=0.02)


def test_gum_validation_9_2_3():
    # GUM: [-3.92, 3.92]; MCM: [-3.88, 3.88]; d = 0.04.
    # With u(y) = 2.0 (two digits) the tolerance is 0.05: validated.
    # With u(y) = 2.00 (three digits) it is 0.005: not validated.
    xs = [type_b_rectangular(math.sqrt(3.0), name=f"X{i}") for i in range(4)]
    gum = propagate(add4, xs)
    mc = monte_carlo(add4, xs, rng=20083)
    assert validate_gum(gum, mc, significant_digits=2).passed
    assert not validate_gum(gum, mc, significant_digits=3).passed


def test_numerical_tolerance():
    assert numerical_tolerance(2.0, 2) == pytest.approx(0.05)
    assert numerical_tolerance(0.0234, 2) == pytest.approx(0.0005)
    assert numerical_tolerance(0.0234, 1) == pytest.approx(0.005)


@pytest.mark.parametrize("dist,factory", [
    ("rectangular", lambda u: InputQuantity("x", 1.0, u, distribution="rectangular")),
    ("triangular", lambda u: InputQuantity("x", 1.0, u, distribution="triangular")),
    ("arcsine", lambda u: InputQuantity("x", 1.0, u, distribution="arcsine")),
    ("normal", lambda u: InputQuantity("x", 1.0, u)),
])
def test_sampled_standard_deviation_equals_u(dist, factory):
    q = factory(0.3)
    x = sample_input(q, 400_000, np.random.default_rng(7))
    assert x.mean() == pytest.approx(1.0, abs=2e-3)
    assert x.std() == pytest.approx(0.3, rel=5e-3)


def test_t_distribution_for_type_a():
    # JCGM 101 6.4.9: t_{n-1}(mean, s**2 / n); its standard deviation is
    # s/sqrt(n) * sqrt(nu / (nu - 2)).
    q = type_a([1.0, 1.2, 0.9, 1.1, 1.05, 0.95])
    assert q.distribution == "t" and q.dof == 5
    x = sample_input(q, 1_000_000, np.random.default_rng(11))
    assert x.std() == pytest.approx(q.u * math.sqrt(5 / 3), rel=2e-2)


def test_shortest_interval_for_asymmetric_output():
    # Y = X**2 with X ~ N(0, 1) is chi-squared with 1 dof; the shortest
    # 95 % interval starts at 0, the symmetric one does not.
    x = InputQuantity("X", 0.0, 1.0)
    sym = monte_carlo(lambda x: x**2, [x], rng=5)
    short = monte_carlo(lambda x: x**2, [x], rng=5, shortest=True)
    assert short.low == pytest.approx(0.0, abs=1e-3)
    assert short.high == pytest.approx(stats.chi2.ppf(0.95, 1), rel=5e-3)
    assert (short.high - short.low) < (sym.high - sym.low)


def test_correlated_normal_inputs():
    # Var(a - b) = u_a**2 + u_b**2 - 2 r u_a u_b
    a = InputQuantity("a", 0.0, 1.0)
    b = InputQuantity("b", 0.0, 2.0)
    r = monte_carlo(lambda a, b: a - b, [a, b], correlation={("a", "b"): 0.5}, rng=3)
    assert r.u == pytest.approx(math.sqrt(1 + 4 - 2 * 0.5 * 2), rel=5e-3)


def test_correlated_non_normal_rejected():
    a = InputQuantity("a", 0.0, 1.0, distribution="rectangular")
    b = InputQuantity("b", 0.0, 1.0)
    with pytest.raises(ValueError, match="normal"):
        monte_carlo(lambda a, b: a + b, [a, b], correlation={("a", "b"): 0.5},
                    trials=1000)


def test_model_must_be_vectorised():
    x = InputQuantity("x", 0.0, 1.0)
    with pytest.raises(ValueError, match="one value per trial"):
        monte_carlo(lambda x: 1.0, [x], trials=1000, rng=1)
