"""Verification of the thermistor module with data generated from a known model."""

import math

import numpy as np
import pytest

from pymetrology import InputQuantity
from pymetrology.thermistor import (
    T0_ICE,
    IcePointBetaCalibration,
    divider_ratio,
    ice_point_anchor,
)

FS = 4095.0
BETA = 3320.0
RHO0 = 2.79  # R_ntc / R_fixed at 0 degC


def code_from_rho(rho):
    return FS / (rho + 1.0)


def rho_at(t_c, beta=BETA, rho0=RHO0):
    T = t_c + T0_ICE
    return rho0 * math.exp(beta * (1.0 / T - 1.0 / T0_ICE))


def test_divider_ratio_both_arrangements():
    assert divider_ratio(code_from_rho(2.0), FS) == pytest.approx(2.0, rel=1e-12)
    c = FS * 2.0 / 3.0
    assert divider_ratio(c, FS, ntc_high=False) == pytest.approx(2.0, rel=1e-12)
    with pytest.raises(ValueError):
        divider_ratio(0.0, FS)
    with pytest.raises(ValueError):
        divider_ratio(FS, FS)


def test_anchor_single_run_recovers_rho0():
    codes = np.full(100, code_from_rho(RHO0)) + np.tile([-1.0, 1.0], 50)
    a = ice_point_anchor([codes], FS, BETA, u_ice_K=0.0)
    assert math.exp(a.ln_rho0.value) == pytest.approx(RHO0, rel=1e-5)
    assert a.u_reproducibility == 0.0
    assert a.u_realisation == 0.0


def test_anchor_reproducibility_and_realisation():
    c1 = np.full(50, code_from_rho(RHO0 * 1.001)) + np.tile([-0.5, 0.5], 25)
    c2 = np.full(50, code_from_rho(RHO0 / 1.001)) + np.tile([-0.5, 0.5], 25)
    a = ice_point_anchor([c1, c2], FS, BETA, u_ice_K=0.01)
    half = (max(a.run_means) - min(a.run_means)) / 2.0
    assert a.u_reproducibility == pytest.approx(half / math.sqrt(3.0), rel=1e-12)
    assert a.u_realisation == pytest.approx(0.01 * BETA / T0_ICE**2, rel=1e-12)
    u = math.sqrt(a.u_type_a**2 + a.u_reproducibility**2 + a.u_realisation**2)
    assert a.ln_rho0.u == pytest.approx(u, rel=1e-12)


@pytest.mark.parametrize("t_c", [0.0, 5.0, 20.0, 43.0])
def test_temperature_recovers_model(t_c):
    cal = IcePointBetaCalibration(
        ln_rho0=InputQuantity("ln_rho0", math.log(RHO0), 0.0),
        beta=InputQuantity("beta", BETA, 0.0),
    )
    assert cal.temperature_value(rho_at(t_c)) == pytest.approx(t_c, abs=1e-9)
    assert cal.temperature(rho_at(t_c)).value == pytest.approx(t_c, abs=1e-9)


def test_beta_does_not_contribute_at_the_anchor():
    cal = IcePointBetaCalibration(
        ln_rho0=InputQuantity("ln_rho0", math.log(RHO0), 1e-4),
        beta=InputQuantity("beta", BETA, 30.0),
    )
    b = cal.temperature(RHO0)
    rows = {r.name: r for r in b.rows}
    assert rows["beta"].contribution == pytest.approx(0.0, abs=1e-12)
    # At 0 degC, u(T) = T0**2 / beta * u(ln_rho0)
    assert b.uc == pytest.approx(T0_ICE**2 / BETA * 1e-4, rel=1e-9)


def test_analytic_sensitivities_match_numerical():
    t_c, u_beta = 30.0, 33.2
    cal = IcePointBetaCalibration(
        ln_rho0=InputQuantity("ln_rho0", math.log(RHO0), 2e-4),
        beta=InputQuantity("beta", BETA, u_beta),
        model_error_K=0.2,
    )
    rho = rho_at(t_c)
    b = cal.temperature(rho, u_ln_rho=1e-4)
    h = 1e-3
    num = (cal._celsius(math.log(rho), math.log(RHO0), BETA + h, 0.0)
           - cal._celsius(math.log(rho), math.log(RHO0), BETA - h, 0.0)) / (2 * h)
    rows = {r.name: r for r in b.rows}
    assert rows["beta"].sensitivity == pytest.approx(num, rel=1e-6)
    expected = math.sqrt(sum(r.contribution**2 for r in b.rows))
    assert b.uc == pytest.approx(expected, rel=1e-12)
    assert rows["delta_model"].contribution == pytest.approx(0.2 / math.sqrt(3.0))


def test_model_error_as_function_of_temperature():
    cal = IcePointBetaCalibration(
        ln_rho0=InputQuantity("ln_rho0", math.log(RHO0), 0.0),
        beta=InputQuantity("beta", BETA, 0.0),
        model_error_K=lambda t: 0.01 * t,
    )
    assert cal.temperature(RHO0).uc == pytest.approx(0.0, abs=1e-12)
    b = cal.temperature(rho_at(20.0))
    assert b.uc == pytest.approx(0.2 / math.sqrt(3.0), rel=1e-9)
