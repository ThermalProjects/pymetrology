"""Verification against GUM example H.2: simultaneous resistance and reactance
measurement (JCGM 100:2008, approach 1 of H.2.3).

Five sets of simultaneous observations of V, I and phi (Table H.2). Reference
results (Table H.2 and H.3): V = 4.9990 V, I = 19.6610 mA, phi = 1.04446 rad;
s(V) = 0.0032 V, s(I) = 0.0095 mA, s(phi) = 0.00075 rad;
r(V, I) = -0.36, r(V, phi) = 0.86, r(I, phi) = -0.65;
R = 127.732 ohm, u(R) = 0.071 ohm; X = 219.847 ohm, u(X) = 0.295 ohm;
Z = 254.260 ohm, u(Z) = 0.236 ohm;
r(R, X) = -0.588, r(R, Z) = -0.485, r(X, Z) = 0.993.
"""

import numpy as np
import pytest

from pymetrology.evaluation import InputQuantity, type_a
from pymetrology.propagation import propagate, propagate_multivariate

V_OBS = [5.007, 4.994, 5.005, 4.990, 4.999]                  # V
I_OBS = [19.663e-3, 19.639e-3, 19.640e-3, 19.685e-3, 19.678e-3]  # A
PHI_OBS = [1.0456, 1.0438, 1.0468, 1.0428, 1.0433]         # rad


@pytest.fixture(scope="module")
def inputs():
    v = type_a(V_OBS, name="V")
    i = type_a(I_OBS, name="I")
    phi = type_a(PHI_OBS, name="phi")
    obs = np.vstack([V_OBS, I_OBS, PHI_OBS])
    r = np.corrcoef(obs)
    corr = {("V", "I"): r[0, 1], ("V", "phi"): r[0, 2], ("I", "phi"): r[1, 2]}
    return v, i, phi, corr


def test_input_estimates(inputs):
    v, i, phi, corr = inputs
    assert v.value == pytest.approx(4.9990, abs=5e-5)
    assert i.value == pytest.approx(19.6610e-3, abs=5e-8)
    assert phi.value == pytest.approx(1.04446, abs=5e-6)
    assert v.u == pytest.approx(0.0032, abs=5e-5)
    assert i.u == pytest.approx(0.0095e-3, abs=5e-8)
    assert phi.u == pytest.approx(0.00075, abs=5e-6)
    assert corr[("V", "I")] == pytest.approx(-0.36, abs=0.005)
    assert corr[("V", "phi")] == pytest.approx(0.86, abs=0.005)
    assert corr[("I", "phi")] == pytest.approx(-0.65, abs=0.005)


def model(v, i, phi):
    z = v / i
    return np.array([z * np.cos(phi), z * np.sin(phi), z])


def test_outputs_and_uncertainties(inputs):
    v, i, phi, corr = inputs
    res = propagate_multivariate(model, [v, i, phi], correlation=corr)
    assert res.values == pytest.approx([127.732, 219.847, 254.260], abs=5e-4)
    assert res.u == pytest.approx([0.071, 0.295, 0.236], abs=1e-3)


def test_output_correlations(inputs):
    v, i, phi, corr = inputs
    r = propagate_multivariate(model, [v, i, phi], correlation=corr).correlation
    assert r[0, 1] == pytest.approx(-0.588, abs=5e-4)
    assert r[0, 2] == pytest.approx(-0.485, abs=5e-4)
    assert r[1, 2] == pytest.approx(0.993, abs=5e-4)


def test_scalar_propagation_with_correlation_matches_multivariate(inputs):
    v, i, phi, corr = inputs
    mv = propagate_multivariate(model, [v, i, phi], correlation=corr)
    for k, f in enumerate([lambda v, i, p: v / i * np.cos(p),
                           lambda v, i, p: v / i * np.sin(p),
                           lambda v, i, p: v / i]):
        b = propagate(f, [v, i, phi], correlation=corr)
        assert b.uc == pytest.approx(mv.u[k], rel=1e-9)


def test_correlation_changes_uncertainty(inputs):
    # Ignoring the correlations gives a different u(R): they matter here.
    v, i, phi, corr = inputs
    with_r = propagate(lambda v, i, p: v / i * np.cos(p), [v, i, phi], correlation=corr)
    without = propagate(lambda v, i, p: v / i * np.cos(p), [v, i, phi])
    assert abs(with_r.uc - without.uc) / with_r.uc > 0.1


def test_invalid_correlation_matrix_rejected():
    a = InputQuantity("a", 1.0, 0.1)
    b = InputQuantity("b", 1.0, 0.1)
    c = InputQuantity("c", 1.0, 0.1)
    bad = {("a", "b"): 0.9, ("a", "c"): 0.9, ("b", "c"): -0.9}
    with pytest.raises(ValueError, match="positive semi-definite"):
        propagate(lambda a, b, c: a + b + c, [a, b, c], correlation=bad)
    with pytest.raises(ValueError, match="unknown"):
        propagate(lambda a, b: a + b, [a, b], correlation={("a", "z"): 0.1})
