"""Verification of the calibration module.

GUM H.3 (thermometer calibration): eleven pairs (t_k, b_k), model
b = y1 + y2 (t - t0) with t0 = 20 degC, unweighted least squares. Reference
results (GUM H.3.3-H.3.6): y1 = -0.1712 degC, s(y1) = 0.0029 degC;
y2 = 0.00218, s(y2) = 0.00067; r(y1, y2) = -0.930; s = 0.0035 degC with
nu = 9; predicted correction at t = 30 degC: b = -0.1494 degC,
u(b) = 0.0041 degC.

The weighted and effective-variance fits are checked against closed-form
results for the straight line (ISO/TS 28037 clause 6) and against data
generated from known Steinhart-Hart coefficients.
"""

import math

import numpy as np
import pytest

from pymetrology.calibration import (
    chi2_test,
    fit_linear_basis,
    fit_steinhart_hart,
    select_steinhart_hart,
    straight_line_basis,
)

T_H3 = np.array([21.521, 22.012, 22.512, 23.003, 23.507, 23.999,
                 24.513, 25.002, 25.503, 26.010, 26.511])
B_H3 = np.array([-0.171, -0.169, -0.166, -0.159, -0.164, -0.165,
                 -0.156, -0.157, -0.159, -0.161, -0.160])

# Coefficients of a typical 10 kohm NTC (1/K), used to generate test data.
SH_A, SH_B, SH_C = 1.129148e-3, 2.34125e-4, 8.76741e-8


def sh_temperature(R, a=SH_A, b=SH_B, c=SH_C, d=0.0):
    L = np.log(R)
    return 1.0 / (a + b * L + d * L**2 + c * L**3)


def sh_resistance(T, a=SH_A, b=SH_B, c=SH_C, d=0.0):
    out = []
    for t in np.atleast_1d(T):
        lo, hi = math.log(1.0), math.log(1e7)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 1.0 / (a + b * mid + d * mid**2 + c * mid**3) > t:
                lo = mid
            else:
                hi = mid
        out.append(math.exp(0.5 * (lo + hi)))
    return np.array(out)


# --------------------------------------------------------------- GUM H.3

@pytest.fixture(scope="module")
def h3():
    basis, dbasis = straight_line_basis()
    return fit_linear_basis(T_H3 - 20.0, B_H3, basis, dbasis=dbasis)


def test_gum_h3_parameters(h3):
    assert h3.params[0] == pytest.approx(-0.1712, abs=5e-5)
    assert h3.params[1] == pytest.approx(0.00218, abs=5e-6)
    assert h3.u[0] == pytest.approx(0.0029, abs=5e-5)
    assert h3.u[1] == pytest.approx(0.00067, abs=5e-6)
    assert h3.correlation[0, 1] == pytest.approx(-0.930, abs=5e-4)
    assert h3.s == pytest.approx(0.0035, abs=5e-5)
    assert h3.dof == 9
    assert h3.chi2 is None


def test_gum_h3_prediction_at_30C(h3):
    b, u = h3.predict(10.0)
    assert b[0] == pytest.approx(-0.1494, abs=5e-5)
    assert u[0] == pytest.approx(0.0041, abs=5e-5)


# ------------------------------------------------- weighted straight line

def test_wls_straight_line_closed_form():
    # ISO/TS 28037 6.2: weighted least squares with known u(y).
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 10.0, 12)
    uy = 0.05 + 0.01 * x
    y = 1.5 + 0.8 * x + uy * rng.standard_normal(x.size)
    basis, dbasis = straight_line_basis()
    fit = fit_linear_basis(x, y, basis, u_y=uy, dbasis=dbasis)
    w = 1 / uy**2
    S, Sx, Sy = w.sum(), (w * x).sum(), (w * y).sum()
    Sxx, Sxy = (w * x * x).sum(), (w * x * y).sum()
    D = S * Sxx - Sx**2
    b = (S * Sxy - Sx * Sy) / D
    a = (Sxx * Sy - Sx * Sxy) / D
    assert fit.params == pytest.approx([a, b], rel=1e-10)
    assert fit.covariance[0, 0] == pytest.approx(Sxx / D, rel=1e-10)
    assert fit.covariance[1, 1] == pytest.approx(S / D, rel=1e-10)
    assert fit.covariance[0, 1] == pytest.approx(-Sx / D, rel=1e-10)
    assert fit.chi2 == pytest.approx(np.sum(w * (y - a - b * x) ** 2), rel=1e-10)


def test_inverse_evaluation_straight_line():
    # ISO/TS 28037 6.4: u(x0)^2 = [u(y0)^2 + u(a)^2 + x0^2 u(b)^2
    #                              + 2 x0 cov(a, b)] / b^2
    rng = np.random.default_rng(2)
    x = np.linspace(0.0, 10.0, 11)
    y = 2.0 + 0.5 * x + 0.02 * rng.standard_normal(x.size)
    basis, dbasis = straight_line_basis()
    fit = fit_linear_basis(x, y, basis, u_y=0.02, dbasis=dbasis)
    a, b = fit.params
    C = fit.covariance
    x0, ux0 = fit.inverse(4.6, u_y0=0.03)
    assert x0 == pytest.approx((4.6 - a) / b, rel=1e-12)
    expected = math.sqrt(0.03**2 + C[0, 0] + x0**2 * C[1, 1] + 2 * x0 * C[0, 1]) / abs(b)
    assert ux0 == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError, match="calibrated range"):
        fit.inverse(100.0)


def test_effective_variance_reduces_to_wls_without_u_x():
    x = np.linspace(1.0, 5.0, 8)
    y = 3.0 - 0.4 * x + np.array([0.01, -0.02, 0.0, 0.015, -0.01, 0.005, 0.0, -0.005])
    basis, dbasis = straight_line_basis()
    f1 = fit_linear_basis(x, y, basis, u_y=0.02, dbasis=dbasis)
    f2 = fit_linear_basis(x, y, basis, u_y=0.02, u_x=0.0, dbasis=dbasis)
    assert f2.params == pytest.approx(f1.params, rel=1e-12)


def test_effective_variance_straight_line():
    # For y = a + b x the effective variance is u(y)^2 + b^2 u(x)^2.
    rng = np.random.default_rng(3)
    x_true = np.linspace(0.0, 20.0, 15)
    ux, uy = 0.1, 0.05
    x = x_true + ux * rng.standard_normal(x_true.size)
    y = 1.0 + 2.0 * x_true + uy * rng.standard_normal(x_true.size)
    basis, dbasis = straight_line_basis()
    fit = fit_linear_basis(x, y, basis, u_y=uy, u_x=ux, dbasis=dbasis)
    b = fit.params[1]
    assert fit.u_eff == pytest.approx(np.full(x.size, math.sqrt(uy**2 + b**2 * ux**2)),
                                      rel=1e-9)
    assert fit.iterations >= 1


def test_chi2_test_requires_weighted_fit(h3):
    with pytest.raises(ValueError, match="weighted"):
        chi2_test(h3, 0.05)


# ------------------------------------------------------- Steinhart-Hart

T_CAL = np.array([273.15, 283.15, 293.15, 303.15, 313.15, 323.15, 333.15])


def test_steinhart_hart_recovers_exact_coefficients():
    R = sh_resistance(T_CAL)
    sh = fit_steinhart_hart(R, T_CAL, u_R=0.0, u_T=0.01)
    assert sh.coefficients == pytest.approx([SH_A, SH_B, SH_C], rel=1e-7)
    assert sh.fit.chi2 == pytest.approx(0.0, abs=1e-8)
    T, _ = sh.temperature(R)
    assert T == pytest.approx(T_CAL, abs=1e-8)


def test_steinhart_hart_temperature_uncertainty_includes_u_R():
    R = sh_resistance(T_CAL)
    sh = fit_steinhart_hart(R, T_CAL, u_R=0.0, u_T=0.01)
    _, u0 = sh.temperature(R[3])
    _, u1 = sh.temperature(R[3], u_R=0.001 * R[3])
    # dT/dR from the model: dT/dR = -T^2 (b + 3 c L^2) / R
    L = math.log(R[3])
    dTdR = -T_CAL[3] ** 2 * (SH_B + 3 * SH_C * L**2) / R[3]
    assert u1[0] == pytest.approx(math.hypot(u0[0], dTdR * 0.001 * R[3]), rel=1e-6)


def test_selection_keeps_three_terms_for_consistent_data():
    rng = np.random.default_rng(4)
    T_ref = np.linspace(273.15, 343.15, 15)
    R = sh_resistance(T_ref)
    u_T, u_rel_R = 0.02, 2e-4
    T_meas = T_ref + u_T * rng.standard_normal(T_ref.size)
    R_meas = R * (1 + u_rel_R * rng.standard_normal(R.size))
    sel = select_steinhart_hart(R_meas, T_meas, u_R=u_rel_R * R_meas, u_T=u_T,
                                significance=0.05)
    assert sel.selected.terms == 3 and sel.consistent and sel.four_term is None


def test_selection_adds_quadratic_term_when_needed():
    # Data generated with a (ln R)^2 term the 3-term model cannot follow.
    T_ref = np.linspace(273.15, 343.15, 15)
    # With d = 1e-5 1/K the 3-term model misfits by up to about 13 mK, well
    # above u_T = 5 mK.
    d = 1e-5
    R = sh_resistance(T_ref, d=d)
    sel = select_steinhart_hart(R, T_ref, u_R=0.0, u_T=0.005, significance=0.05)
    assert sel.selected.terms == 4
    assert not chi2_test(sel.three_term.fit, 0.05)
    assert sel.consistent
