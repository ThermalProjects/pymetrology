"""NTC thermistor channels anchored at the ice point.

A thermistor read through a ratiometric voltage divider gives, from the ADC
code, the ratio ``rho = R_ntc / R_fixed``. Dividing by the ratio measured at
the ice point, ``rho_0``, removes the value of the fixed resistor and of the
ADC reference from the measurement: only their stability between the ice
point and the measurement matters. The temperature follows from the beta
model referred to the ice point,

    1/T = 1/T_0 + ln(rho / rho_0) / beta,        T_0 = 273.15 K,

so the calibration needs one fixed point (the ice point, realised in the
laboratory) and the beta constant of the thermistor curve. The uncertainty
budget has four inputs:

- ``ln_rho``: the reading (Type A or ADC noise and quantisation);
- ``ln_rho0``: the ice-point anchor (Type A of each run, reproducibility
  between runs and realisation of the ice point);
- ``beta``: the material constant (Type B, from the manufacturer);
- ``delta_model``: the deviation of the real R-T curve from the beta model
  between the anchor and the measurement (Type B, additive in temperature).

The first-order law of propagation (GUM 5.1.2) is applied through
:func:`pymetrology.propagate`.

References
----------
JCGM 100:2008 (GUM), 4.2, 4.3, 5.1. ITS-90 and the ice point: BIPM,
Guide to the Realization of the ITS-90, Fixed points, 2018 (the ice point is
0.01 K below the triple point of water).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence, Union

import numpy as np

from .adc import effective_sample_size
from .evaluation import InputQuantity
from .propagation import UncertaintyBudget, propagate

__all__ = [
    "T0_ICE",
    "divider_ratio",
    "IcePointAnchor",
    "ice_point_anchor",
    "IcePointBetaCalibration",
]

#: Thermodynamic temperature of the ice point, K.
T0_ICE = 273.15


def divider_ratio(code, full_scale: float, ntc_high: bool = True):
    """Ratio ``R_ntc / R_fixed`` of a ratiometric divider from an ADC code.

    Parameters
    ----------
    code : float or array_like
        ADC code (or mean code), with ``0 < code < full_scale``.
    full_scale : float
        Code that corresponds to the divider supply (``2**bits - 1`` for an
        ADC whose reference is the divider supply).
    ntc_high : bool
        True when the thermistor is between the supply and the ADC input and
        the fixed resistor goes to ground (``rho = full_scale/code - 1``);
        False for the opposite arrangement (``rho = code/(full_scale - code)``).
    """
    c = np.asarray(code, dtype=float)
    if np.any(c <= 0) or np.any(c >= full_scale):
        raise ValueError("code must lie strictly between 0 and full_scale")
    r = full_scale / c - 1.0 if ntc_high else c / (full_scale - c)
    return float(r) if r.ndim == 0 else r


@dataclass(frozen=True)
class IcePointAnchor:
    """Ice-point anchor of one channel: ``ln rho_0`` and its budget.

    Attributes
    ----------
    ln_rho0 : InputQuantity
        Estimate of ``ln(rho_0)`` with its combined standard uncertainty.
    run_means : tuple of float
        Mean ``ln(rho)`` of each ice-point run.
    u_type_a : float
        Largest Type A standard uncertainty of a run mean (AR(1) corrected).
    u_reproducibility : float
        Half the range of the run means, as a rectangular distribution.
    u_realisation : float
        Standard uncertainty of the realised ice point, converted to
        ``ln(rho)`` with the slope ``beta / T_0**2``.
    """

    ln_rho0: InputQuantity
    run_means: tuple
    u_type_a: float
    u_reproducibility: float
    u_realisation: float


def ice_point_anchor(
    runs: Sequence,
    full_scale: float,
    beta: float,
    u_ice_K: float,
    ntc_high: bool = True,
    name: str = "ln_rho0",
) -> IcePointAnchor:
    """Anchor a thermistor channel at the ice point from one or more runs.

    Parameters
    ----------
    runs : sequence of array_like
        ADC codes recorded in the ice bath, one array per run (only the
        stable recording phase).
    full_scale : float
        See :func:`divider_ratio`.
    beta : float
        Beta constant used to convert ``u_ice_K`` into ``ln(rho)``.
    u_ice_K : float
        Standard uncertainty of the realised ice point, in K (water purity,
        immersion, stability of the bath), stated by the user.
    ntc_high : bool
        See :func:`divider_ratio`.
    name : str
        Name of the returned input quantity.

    Notes
    -----
    The estimate is the mean of the run means. Its standard uncertainty
    combines in quadrature the largest Type A uncertainty of a run mean
    (with the AR(1) effective sample size, because consecutive readings of
    an acquisition chain are correlated), the reproducibility between runs
    (half the range of the run means as the half-width of a rectangular
    distribution, GUM 4.3.7) and the realisation of the ice point.
    """
    if len(runs) < 1:
        raise ValueError("at least one ice-point run is needed")
    if not (beta > 0 and u_ice_K >= 0):
        raise ValueError("beta must be positive and u_ice_K non-negative")
    means, uas = [], []
    for codes in runs:
        lr = np.log(divider_ratio(np.asarray(codes, dtype=float), full_scale, ntc_high))
        if lr.ndim != 1 or lr.size < 2:
            raise ValueError("each run needs at least 2 readings")
        n_eff = effective_sample_size(lr)
        means.append(float(lr.mean()))
        uas.append(float(lr.std(ddof=1)) / math.sqrt(n_eff))
    means = np.array(means)
    u_a = max(uas)
    u_rep = (means.max() - means.min()) / 2.0 / math.sqrt(3.0) if means.size > 1 else 0.0
    u_real = u_ice_K * beta / T0_ICE**2
    u = math.sqrt(u_a**2 + u_rep**2 + u_real**2)
    q = InputQuantity(name=name, value=float(means.mean()), u=u,
                      method="ice point (Type A, reproducibility, realisation)")
    return IcePointAnchor(ln_rho0=q, run_means=tuple(float(m) for m in means),
                          u_type_a=u_a, u_reproducibility=u_rep, u_realisation=u_real)


@dataclass(frozen=True)
class IcePointBetaCalibration:
    """Thermistor channel calibrated at the ice point with a beta model.

    Attributes
    ----------
    ln_rho0 : InputQuantity
        Ice-point anchor (from :func:`ice_point_anchor`).
    beta : InputQuantity
        Beta constant, K, with its Type B uncertainty.
    model_error_K : float or callable
        Half-width, in K, of a rectangular distribution for the deviation of
        the real R-T curve from the beta model. A float applies the same
        half-width at every temperature; a callable ``f(t_celsius)`` gives it
        as a function of the estimated temperature (it should be zero at the
        anchor). It must come from a stated source, for example a
        manufacturer R-T table.
    """

    ln_rho0: InputQuantity
    beta: InputQuantity
    model_error_K: Union[float, Callable[[float], float]] = 0.0

    def __post_init__(self):
        if not callable(self.model_error_K) and not self.model_error_K >= 0:
            raise ValueError("model_error_K must be non-negative")

    def _model_half_width(self, t_celsius: float) -> float:
        m = self.model_error_K
        a = float(m(t_celsius)) if callable(m) else float(m)
        if not a >= 0:
            raise ValueError("model error half-width must be non-negative")
        return a

    @staticmethod
    def _celsius(ln_rho, ln_rho0, beta, delta):
        return 1.0 / (1.0 / T0_ICE + (ln_rho - ln_rho0) / beta) - T0_ICE + delta

    def temperature_value(self, rho) -> float:
        """Temperature in degC for a ratio ``rho``, without uncertainty."""
        return self._celsius(math.log(rho), self.ln_rho0.value, self.beta.value, 0.0)

    def temperature(self, rho: float, u_ln_rho: float = 0.0,
                    dof_ln_rho: float = math.inf) -> UncertaintyBudget:
        """Temperature in degC with its uncertainty budget.

        Parameters
        ----------
        rho : float
            Ratio ``R_ntc / R_fixed`` of the reading (:func:`divider_ratio`).
        u_ln_rho : float
            Standard uncertainty of ``ln(rho)`` of the reading.
        dof_ln_rho : float
            Degrees of freedom of ``u_ln_rho``.
        """
        if not rho > 0:
            raise ValueError("rho must be positive")
        half = self._model_half_width(self.temperature_value(rho))
        inputs = [
            InputQuantity("ln_rho", math.log(rho), float(u_ln_rho), dof=dof_ln_rho,
                          method="reading"),
            self.ln_rho0,
            self.beta,
            InputQuantity("delta_model", 0.0, half / math.sqrt(3.0),
                          method="Type B, rectangular (beta model)",
                          distribution="rectangular"),
        ]
        T = 1.0 / (1.0 / T0_ICE + (inputs[0].value - self.ln_rho0.value) / self.beta.value)
        d_lnr = -T**2 / self.beta.value
        d_beta = T**2 * (inputs[0].value - self.ln_rho0.value) / self.beta.value**2
        sens = {"ln_rho": d_lnr, self.ln_rho0.name: -d_lnr,
                self.beta.name: d_beta, "delta_model": 1.0}
        return propagate(self._celsius, inputs, sensitivities=sens)
