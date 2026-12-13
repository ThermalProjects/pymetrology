"""Verification against GUM example H.1: end-gauge calibration (JCGM 100:2008).

Model (GUM H.1.1): l = l_s + d - l_s (delta_alpha * theta + alpha_s * delta_theta).
Lengths in nm, temperatures in degC. Reference results (GUM H.1.4-H.1.6):
l = 50 000 838 nm, u_c(l) = 32 nm, nu_eff = 16, k = t_95(16) = 2.12,
U_95 = 67 to 68 nm depending on whether u_c is rounded before multiplying.
"""

import math

import pytest

from pymetrology.evaluation import (
    InputQuantity,
    type_b_normal,
    type_b_rectangular,
    type_b_u_shaped,
)
from pymetrology.propagation import propagate


@pytest.fixture(scope="module")
def inputs():
    # H.1.3.1: calibration certificate, U = 0.075 um with k = 3, nu = 18
    ls = type_b_normal(75.0, 3.0, value=50_000_623.0, name="l_s", dof=18)

    # H.1.3.2: measured difference d from three components (Table H.1)
    d_bar = InputQuantity("d_bar", 215.0, 5.8, dof=24)
    d1 = InputQuantity("d_1", 0.0, 3.9, dof=5)
    d2 = InputQuantity("d_2", 0.0, 6.7, dof=8)
    bd = propagate(lambda a, b, c: a + b + c, [d_bar, d1, d2])
    d = InputQuantity("d", bd.value, bd.uc, dof=bd.dof_eff)

    # H.1.3.3: thermal expansion coefficient, rectangular +/- 2e-6 /degC
    alpha_s = type_b_rectangular(2e-6, value=11.5e-6, name="alpha_s")

    # H.1.3.4: temperature deviation: mean 0.2 degC uncertainty and a
    # cyclic variation of amplitude 0.5 degC (U-shaped)
    theta_bar = InputQuantity("theta_bar", -0.1, 0.2)
    delta = type_b_u_shaped(0.5, name="Delta")
    bt = propagate(lambda a, b: a + b, [theta_bar, delta])
    theta = InputQuantity("theta", bt.value, bt.uc)

    # H.1.3.5: difference of expansion coefficients, rectangular +/- 1e-6,
    # 10 % reliability -> nu = 50
    d_alpha = type_b_rectangular(1e-6, name="delta_alpha", relative_uncertainty=0.10)

    # H.1.3.6: temperature difference, rectangular +/- 0.05 degC,
    # 50 % reliability -> nu = 2
    d_theta = type_b_rectangular(0.05, name="delta_theta", relative_uncertainty=0.50)

    return {"ls": ls, "d": d, "alpha_s": alpha_s, "theta": theta,
            "d_alpha": d_alpha, "d_theta": d_theta, "bd": bd, "bt": bt}


def model(ls, d, alpha_s, theta, d_alpha, d_theta):
    return ls + d - ls * (d_alpha * theta + alpha_s * d_theta)


@pytest.fixture(scope="module")
def budget(inputs):
    order = ["ls", "d", "alpha_s", "theta", "d_alpha", "d_theta"]
    return propagate(model, [inputs[k] for k in order])


def test_component_d(inputs):
    # Table H.1: u(d) = 9.7 nm, nu = 25.6 (computed from rounded u(d))
    assert round(inputs["bd"].uc, 1) == 9.7
    assert inputs["bd"].dof_eff == pytest.approx(25.6, abs=0.3)


def test_component_theta(inputs):
    # H.1.3.4: u(theta) = 0.41 degC
    assert round(inputs["bt"].uc, 2) == 0.41


def test_input_uncertainties(inputs):
    assert inputs["ls"].u == pytest.approx(25.0)
    assert round(inputs["alpha_s"].u * 1e6, 1) == 1.2
    assert round(inputs["d_alpha"].u * 1e6, 2) == 0.58
    assert inputs["d_alpha"].dof == pytest.approx(50.0)
    assert round(inputs["d_theta"].u, 3) == 0.029
    assert inputs["d_theta"].dof == pytest.approx(2.0)


def test_sensitivities_match_analytical(inputs, budget):
    # GUM H.1.3: c(delta_alpha) = -l_s theta, c(delta_theta) = -l_s alpha_s
    s = {r.name: r.sensitivity for r in budget.rows}
    ls, theta, alpha_s = inputs["ls"].value, inputs["theta"].value, inputs["alpha_s"].value
    assert s["delta_alpha"] == pytest.approx(-ls * theta, rel=1e-6)
    assert s["delta_theta"] == pytest.approx(-ls * alpha_s, rel=1e-6)
    assert s["l_s"] == pytest.approx(1.0, rel=1e-6)
    assert s["d"] == pytest.approx(1.0, rel=1e-6)


def test_contributions_table_h1(budget):
    c = {r.name: r.contribution for r in budget.rows}
    assert round(c["l_s"]) == 25
    assert round(c["d"], 1) == 9.7
    assert c["alpha_s"] == pytest.approx(0.0, abs=1e-6)
    assert c["theta"] == pytest.approx(0.0, abs=1e-6)
    assert round(c["delta_alpha"], 1) == 2.9
    assert round(c["delta_theta"], 1) == pytest.approx(16.6, abs=0.1)


def test_result_h1(budget):
    assert budget.value == pytest.approx(50_000_838.0, abs=0.5)
    assert round(budget.uc) == 32
    assert math.floor(budget.dof_eff) == 16
    k, U = budget.expanded(0.95)
    assert k == pytest.approx(2.12, abs=0.005)
    assert 67.0 <= U <= 68.0
