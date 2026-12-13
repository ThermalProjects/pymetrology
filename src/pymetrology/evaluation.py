"""Evaluation of standard uncertainty of input quantities (GUM, clause 4).

Type A evaluation uses the statistical analysis of a series of observations
(GUM 4.2). Type B evaluation uses other information, here a probability
distribution assigned to the input quantity (GUM 4.3). Each evaluation returns
an :class:`InputQuantity` that carries the estimate, its standard uncertainty
and its degrees of freedom, ready for :func:`pymetrology.propagate`.

References
----------
JCGM 100:2008, Evaluation of measurement data - Guide to the expression of
uncertainty in measurement (GUM), clauses 4.2, 4.3 and G.4.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .adc import effective_sample_size

__all__ = [
    "InputQuantity",
    "type_a",
    "type_b_rectangular",
    "type_b_triangular",
    "type_b_u_shaped",
    "type_b_normal",
    "dof_from_relative_uncertainty",
    "DISTRIBUTIONS",
]


@dataclass(frozen=True)
class InputQuantity:
    """Estimate of an input quantity with its standard uncertainty.

    Attributes
    ----------
    name : str
        Symbol of the input quantity (used in uncertainty budgets).
    value : float
        Estimate x_i of the input quantity.
    u : float
        Standard uncertainty u(x_i), in the same unit as ``value``.
    dof : float
        Degrees of freedom of u(x_i). ``math.inf`` when the uncertainty is
        regarded as exactly known (GUM G.4.3).
    method : str
        How u(x_i) was obtained (for the budget table).
    distribution : str
        Probability distribution assigned to the input quantity, used by the
        Monte Carlo method (JCGM 101:2008, Table 1): ``"normal"``,
        ``"rectangular"``, ``"triangular"``, ``"arcsine"`` (U-shaped) or
        ``"t"`` (scaled and shifted t-distribution with ``dof`` degrees of
        freedom, assigned to a Type A evaluation, JCGM 101 6.4.9). The law of
        propagation of uncertainty uses only ``value``, ``u`` and ``dof``.
    """

    name: str
    value: float
    u: float
    dof: float = math.inf
    method: str = ""
    distribution: str = "normal"

    def __post_init__(self):
        if not math.isfinite(self.value):
            raise ValueError(f"{self.name}: value must be finite")
        if not (self.u >= 0 and math.isfinite(self.u)):
            raise ValueError(f"{self.name}: u must be finite and non-negative")
        if not self.dof > 0:
            raise ValueError(f"{self.name}: dof must be positive")
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(
                f"{self.name}: distribution must be one of {sorted(DISTRIBUTIONS)}"
            )


#: Distributions understood by :func:`pymetrology.monte_carlo`.
DISTRIBUTIONS = frozenset({"normal", "rectangular", "triangular", "arcsine", "t"})


def dof_from_relative_uncertainty(relative_uncertainty: float) -> float:
    """Degrees of freedom of a Type B standard uncertainty (GUM G.4.2).

    ``nu = 1/2 * (Delta u / u)**-2``, where ``Delta u / u`` is the judged
    relative uncertainty of the standard uncertainty itself. For example, a
    relative uncertainty of 0.25 gives 8 degrees of freedom.
    """
    r = float(relative_uncertainty)
    if not r > 0:
        raise ValueError("relative_uncertainty must be positive")
    return 0.5 / r**2


def type_a(
    observations,
    name: str = "x",
    correct_autocorrelation: bool = False,
) -> InputQuantity:
    """Type A evaluation from repeated observations (GUM 4.2).

    The estimate is the arithmetic mean (GUM 4.2.1). The standard uncertainty
    is the experimental standard deviation of the mean, ``s / sqrt(n)``
    (GUM 4.2.3), with ``n - 1`` degrees of freedom (GUM G.3.3).

    Parameters
    ----------
    observations : array_like
        Independent repeated observations of the input quantity.
    name : str
        Symbol of the input quantity.
    correct_autocorrelation : bool
        If True, ``n`` is replaced by the effective number of independent
        observations under an AR(1) model (see
        :func:`pymetrology.effective_sample_size`), both in ``s / sqrt(n)``
        and in the degrees of freedom. Use it for consecutive readings of an
        acquisition chain, which are often correlated; the GUM assumes
        independent observations (GUM 4.2.7).
    """
    q = np.asarray(observations, dtype=float)
    if q.ndim != 1 or q.size < 2:
        raise ValueError("observations must be a 1-D array with at least 2 values")
    n = q.size
    mean = float(q.mean())
    s = float(q.std(ddof=1))
    n_used = effective_sample_size(q) if correct_autocorrelation else float(n)
    u = s / math.sqrt(n_used)
    dof = max(n_used - 1.0, 1.0)
    method = "Type A" + (" (AR(1) n_eff)" if correct_autocorrelation else "")
    return InputQuantity(name=name, value=mean, u=u, dof=dof, method=method,
                         distribution="t")


def _type_b(name, value, u, dof, relative_uncertainty, method, distribution):
    if relative_uncertainty is not None:
        if dof is not None:
            raise ValueError("give either dof or relative_uncertainty, not both")
        dof = dof_from_relative_uncertainty(relative_uncertainty)
    return InputQuantity(
        name=name, value=float(value), u=float(u),
        dof=math.inf if dof is None else float(dof), method=method,
        distribution=distribution,
    )


def type_b_rectangular(
    half_width: float, value: float = 0.0, name: str = "x",
    dof: float | None = None, relative_uncertainty: float | None = None,
) -> InputQuantity:
    """Type B evaluation, rectangular distribution of half-width ``a``.

    ``u = a / sqrt(3)`` (GUM 4.3.7).
    """
    a = _check_half_width(half_width)
    return _type_b(name, value, a / math.sqrt(3.0), dof, relative_uncertainty,
                   "Type B, rectangular", "rectangular")


def type_b_triangular(
    half_width: float, value: float = 0.0, name: str = "x",
    dof: float | None = None, relative_uncertainty: float | None = None,
) -> InputQuantity:
    """Type B evaluation, symmetric triangular distribution of half-width ``a``.

    ``u = a / sqrt(6)`` (GUM 4.3.9).
    """
    a = _check_half_width(half_width)
    return _type_b(name, value, a / math.sqrt(6.0), dof, relative_uncertainty,
                   "Type B, triangular", "triangular")


def type_b_u_shaped(
    half_width: float, value: float = 0.0, name: str = "x",
    dof: float | None = None, relative_uncertainty: float | None = None,
) -> InputQuantity:
    """Type B evaluation, U-shaped (arcsine) distribution of half-width ``a``.

    ``u = a / sqrt(2)``; it describes, for example, a sinusoidal oscillation of
    amplitude ``a`` (GUM H.1.3.4).
    """
    a = _check_half_width(half_width)
    return _type_b(name, value, a / math.sqrt(2.0), dof, relative_uncertainty,
                   "Type B, U-shaped", "arcsine")


def type_b_normal(
    expanded_uncertainty: float, coverage_factor: float, value: float = 0.0,
    name: str = "x", dof: float | None = None,
    relative_uncertainty: float | None = None,
) -> InputQuantity:
    """Type B evaluation from a stated expanded uncertainty ``U`` and factor ``k``.

    ``u = U / k`` (GUM 4.3.3), as for a value taken from a calibration
    certificate.
    """
    U = float(expanded_uncertainty)
    k = float(coverage_factor)
    if not (U >= 0 and k > 0):
        raise ValueError("expanded_uncertainty must be >= 0 and coverage_factor > 0")
    return _type_b(name, value, U / k, dof, relative_uncertainty,
                   f"Type B, normal (U/k, k = {k:g})", "normal")


def _check_half_width(a) -> float:
    a = float(a)
    if not (a >= 0 and math.isfinite(a)):
        raise ValueError("half_width must be finite and non-negative")
    return a
