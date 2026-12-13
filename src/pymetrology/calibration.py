"""Calibration curves with uncertainty: least squares in linear-in-parameter models.

A calibration function ``y = sum_k p_k f_k(x)`` is linear in its parameters
``p_k`` even when the basis functions ``f_k`` are not linear in ``x``. The
straight line of ISO/TS 28037 (``f = 1, x``) and the Steinhart-Hart equation
of a thermistor (``f = 1, ln R, (ln R)**3`` for ``1/T``) are both of this form,
so one estimator covers them:

- no stated uncertainties: ordinary least squares, with the standard
  deviation of the residuals as a Type A estimate of the dispersion of ``y``
  (GUM H.3);
- uncertainties in ``y`` only: weighted least squares (ISO/TS 28037:2010,
  clause 6);
- uncertainties in ``x`` and ``y``: weighted least squares with the effective
  variance ``u_eff**2 = u(y)**2 + (dy/dx)**2 u(x)**2``, iterated until the
  parameters converge (Orear, Am. J. Phys. 50, 912, 1982). For a straight
  line it is an approximation to the generalized distance regression of
  ISO/TS 28037 clause 7, adequate when ``u(x)`` is small compared with the
  range of ``x``.

With stated uncertainties, the fit is checked with the chi-squared test of
ISO/TS 28037 6.3 / 7.3 (:func:`chi2_test`), and the inverse evaluation of a
new measurement (ISO/TS 28037 6.4) is given by :meth:`LinearBasisFit.inverse`.

References
----------
JCGM 100:2008 (GUM), H.3. ISO/TS 28037:2010, Determination and use of
straight-line calibration functions, clauses 6 and 7.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy import optimize, stats

__all__ = [
    "LinearBasisFit",
    "fit_linear_basis",
    "chi2_test",
    "straight_line_basis",
    "SteinhartHartFit",
    "fit_steinhart_hart",
    "select_steinhart_hart",
]

Basis = Sequence[Callable[[np.ndarray], np.ndarray]]


def straight_line_basis():
    """Basis ``(1, x)`` of the straight line ``y = a + b x`` and its derivative."""
    basis = (lambda x: np.ones_like(x), lambda x: x)
    dbasis = (lambda x: np.zeros_like(x), lambda x: np.ones_like(x))
    return basis, dbasis


def _design(basis, x):
    return np.column_stack([np.asarray(f(x), dtype=float) * np.ones_like(x) for f in basis])


@dataclass(frozen=True)
class LinearBasisFit:
    """Result of :func:`fit_linear_basis`.

    Attributes
    ----------
    params : ndarray
        Estimates of the parameters ``p_k``.
    covariance : ndarray
        Their covariance matrix.
    dof : int
        Degrees of freedom ``n - p``.
    residuals : ndarray
        ``y - sum_k p_k f_k(x)``.
    u_eff : ndarray or None
        Standard uncertainty used to weight each point (the effective one
        when ``u(x)`` is given); None for an unweighted fit.
    chi2 : float or None
        Observed chi-squared ``sum (residual / u_eff)**2``; None for an
        unweighted fit.
    s : float
        Standard deviation of the residuals ``sqrt(sum r**2 / (n - p))``
        (unweighted); the Type A dispersion of ``y`` in GUM H.3.
    iterations : int
        Effective-variance iterations performed (0 when ``u(x)`` is not given).
    """

    params: np.ndarray
    covariance: np.ndarray
    dof: int
    residuals: np.ndarray
    u_eff: np.ndarray | None
    chi2: float | None
    s: float
    iterations: int
    basis: tuple = field(repr=False)
    dbasis: tuple | None = field(repr=False)

    @property
    def u(self) -> np.ndarray:
        """Standard uncertainties of the parameters."""
        return np.sqrt(np.diag(self.covariance))

    @property
    def correlation(self) -> np.ndarray:
        """Correlation matrix of the parameters."""
        u = self.u
        return self.covariance / np.outer(u, u)

    @property
    def chi2_p_value(self) -> float | None:
        """Probability of a chi-squared at least as large as observed."""
        if self.chi2 is None or self.dof < 1:
            return None
        return float(stats.chi2.sf(self.chi2, self.dof))

    def _g(self, x):
        return _design(self.basis, np.atleast_1d(np.asarray(x, dtype=float)))

    def slope(self, x) -> np.ndarray:
        """Derivative ``dy/dx`` of the fitted function at ``x``."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if self.dbasis is not None:
            return _design(self.dbasis, x) @ self.params
        h = 1e-6 * np.maximum(np.abs(x), 1.0)
        return (self._g(x + h) - self._g(x - h)) @ self.params / (2 * h)

    def predict(self, x, u_x=None):
        """Value of the calibration function and its standard uncertainty.

        The uncertainty propagates the parameter covariance, ``g^T C g`` with
        ``g = (f_1(x), ..., f_p(x))``, and, when ``u_x`` is given, the
        uncertainty of ``x`` through the slope (GUM 5.1.2; GUM H.3.6 for the
        straight line).

        Returns
        -------
        (y, u_y) : tuple of ndarray
        """
        G = self._g(x)
        y = G @ self.params
        var = np.einsum("ij,jk,ik->i", G, self.covariance, G)
        if u_x is not None:
            var = var + (self.slope(x) * np.asarray(u_x, dtype=float)) ** 2
        return y, np.sqrt(var)

    def inverse(self, y0: float, u_y0: float = 0.0, bracket=None):
        """Inverse evaluation: ``x0`` with ``f(x0) = y0`` and its uncertainty.

        ``u(x0)**2 = (u(y0)**2 + g^T C g) / (dy/dx)**2`` at ``x0``, the
        generalization of ISO/TS 28037 6.4 to any linear-in-parameter model.

        Parameters
        ----------
        y0 : float
            New measured response.
        u_y0 : float
            Its standard uncertainty.
        bracket : (float, float), optional
            Interval of ``x`` that contains the solution. The default is the
            range of the calibration data, so the function is not used
            outside the calibrated range.
        """
        if bracket is None:
            bracket = self._x_range
        lo, hi = bracket

        def f(x):
            return float((self._g(x) @ self.params)[0]) - y0

        try:
            x0 = optimize.brentq(f, lo, hi, xtol=1e-14 * max(abs(lo), abs(hi), 1.0),
                                 rtol=4 * np.finfo(float).eps)
        except ValueError as exc:
            raise ValueError("y0 is outside the calibrated range "
                             f"[{lo:g}, {hi:g}] of x") from exc
        G = self._g(x0)
        var_f = float((G @ self.covariance @ G.T)[0, 0])
        slope = float(self.slope(x0)[0])
        if slope == 0:
            raise ValueError("calibration function has zero slope at x0")
        return x0, math.sqrt((u_y0**2 + var_f)) / abs(slope)

    _x_range: tuple = field(default=(-math.inf, math.inf), repr=False)


def fit_linear_basis(
    x,
    y,
    basis: Basis,
    u_y=None,
    u_x=None,
    dbasis: Basis | None = None,
    max_iter: int = 100,
    rtol: float = 1e-12,
) -> LinearBasisFit:
    """Least-squares fit of ``y = sum_k p_k f_k(x)``.

    Parameters
    ----------
    x, y : array_like
        Calibration data (stimulus and response).
    basis : sequence of callables
        Basis functions ``f_k``, each mapping an array of ``x`` to an array.
    u_y : array_like or float, optional
        Standard uncertainties of ``y``. If neither ``u_y`` nor ``u_x`` is
        given, the fit is unweighted and the parameter covariance is scaled
        by the residual variance ``s**2`` (GUM H.3), with ``n - p`` degrees of
        freedom.
    u_x : array_like or float, optional
        Standard uncertainties of ``x``, included through the effective
        variance. Requires ``u_y``.
    dbasis : sequence of callables, optional
        Derivatives ``f_k'(x)``, used for the slope in the effective
        variance. Numerical differences are used if not given.
    max_iter : int
        Maximum effective-variance iterations.
    rtol : float
        Convergence tolerance on the relative change of the parameters.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    basis = tuple(basis)
    dbasis = tuple(dbasis) if dbasis is not None else None
    n, p = x.size, len(basis)
    if n <= p:
        raise ValueError(f"need more than {p} points to fit {p} parameters")
    if u_x is not None and u_y is None:
        raise ValueError("u_x requires u_y")
    A = _design(basis, x)
    xr = (float(x.min()), float(x.max()))

    if u_y is None:
        params, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ params
        s2 = float(r @ r) / (n - p)
        cov = s2 * np.linalg.inv(A.T @ A)
        return LinearBasisFit(params=params, covariance=cov, dof=n - p, residuals=r,
                              u_eff=None, chi2=None, s=math.sqrt(s2), iterations=0,
                              basis=basis, dbasis=dbasis, _x_range=xr)

    uy = np.broadcast_to(np.asarray(u_y, dtype=float), x.shape).copy()
    if np.any(uy <= 0):
        raise ValueError("u_y must be positive")
    ux = None
    if u_x is not None:
        ux = np.broadcast_to(np.asarray(u_x, dtype=float), x.shape).copy()
        if np.any(ux < 0):
            raise ValueError("u_x must be non-negative")

    def wls(ueff):
        w = 1.0 / ueff
        params, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        return params

    ueff = uy
    params = wls(ueff)
    it = 0
    if ux is not None:
        probe = LinearBasisFit(params=params, covariance=np.eye(p), dof=n - p,
                               residuals=y, u_eff=None, chi2=None, s=0.0,
                               iterations=0, basis=basis, dbasis=dbasis, _x_range=xr)
        for it in range(1, max_iter + 1):
            probe = LinearBasisFit(**{**probe.__dict__, "params": params})
            ueff = np.sqrt(uy**2 + (probe.slope(x) * ux) ** 2)
            new = wls(ueff)
            done = np.allclose(new, params, rtol=rtol, atol=0.0)
            params = new
            if done:
                break
        else:
            raise RuntimeError("effective-variance iteration did not converge")

    W = 1.0 / ueff**2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    r = y - A @ params
    chi2 = float(np.sum(r**2 * W))
    return LinearBasisFit(params=params, covariance=cov, dof=n - p, residuals=r,
                          u_eff=ueff, chi2=chi2, s=math.sqrt(float(r @ r) / (n - p)),
                          iterations=it, basis=basis, dbasis=dbasis, _x_range=xr)


def chi2_test(fit: LinearBasisFit, significance: float) -> bool:
    """Chi-squared test of the consistency of the data with the model.

    Returns True when the observed chi-squared does not exceed the
    ``1 - significance`` quantile of the chi-squared distribution with
    ``n - p`` degrees of freedom (ISO/TS 28037 6.3 and 7.3, which use the
    95 % quantile, i.e. ``significance = 0.05``). The significance level is a
    required argument so that it is fixed by the user before seeing the data.
    """
    if fit.chi2 is None:
        raise ValueError("the chi-squared test needs a weighted fit (give u_y)")
    a = float(significance)
    if not 0 < a < 1:
        raise ValueError("significance must be between 0 and 1")
    return fit.chi2 <= float(stats.chi2.ppf(1.0 - a, fit.dof))


# --------------------------------------------------------------------------
# Steinhart-Hart thermistor calibration
# --------------------------------------------------------------------------

def _sh_basis(terms):
    if terms == 3:
        basis = (lambda L: np.ones_like(L), lambda L: L, lambda L: L**3)
        dbasis = (lambda L: np.zeros_like(L), lambda L: np.ones_like(L),
                  lambda L: 3 * L**2)
    elif terms == 4:
        basis = (lambda L: np.ones_like(L), lambda L: L, lambda L: L**2,
                 lambda L: L**3)
        dbasis = (lambda L: np.zeros_like(L), lambda L: np.ones_like(L),
                  lambda L: 2 * L, lambda L: 3 * L**2)
    else:
        raise ValueError("terms must be 3 or 4")
    return basis, dbasis


@dataclass(frozen=True)
class SteinhartHartFit:
    """Steinhart-Hart calibration of a thermistor.

    The model is ``1/T = a + b ln R + c (ln R)**3`` (``terms=3``) or
    ``1/T = a + b ln R + d (ln R)**2 + c (ln R)**3`` (``terms=4``), with
    ``T`` in kelvin and ``R`` in ohm (Steinhart and Hart, Deep-Sea Research
    15, 497, 1968). It is fitted as a linear-in-parameter model in
    ``L = ln R`` with :func:`fit_linear_basis`.

    Attributes
    ----------
    fit : LinearBasisFit
        The underlying fit of ``1/T`` against ``ln R``; its parameters are
        ``(a, b, c)`` or ``(a, b, d, c)``.
    terms : int
        3 or 4.
    """

    fit: LinearBasisFit
    terms: int

    @property
    def coefficients(self) -> np.ndarray:
        """``(a, b, c)`` or ``(a, b, d, c)``, in 1/K."""
        return self.fit.params

    def temperature(self, R, u_R=None):
        """Temperature in kelvin for resistance ``R`` and its uncertainty.

        The uncertainty combines the calibration (parameter covariance) and,
        when ``u_R`` is given, the uncertainty of the measured resistance:
        ``u(T) = T**2 u(1/T)``.

        Returns
        -------
        (T, u_T) : tuple of ndarray
        """
        R = np.atleast_1d(np.asarray(R, dtype=float))
        if np.any(R <= 0):
            raise ValueError("R must be positive")
        u_L = None if u_R is None else np.asarray(u_R, dtype=float) / R
        inv_t, u_inv = self.fit.predict(np.log(R), u_x=u_L)
        T = 1.0 / inv_t
        return T, T**2 * u_inv


def fit_steinhart_hart(R, T, u_R, u_T, terms: int = 3) -> SteinhartHartFit:
    """Fit the Steinhart-Hart equation to calibration points.

    Parameters
    ----------
    R : array_like
        Thermistor resistances, in ohm.
    T : array_like
        Reference temperatures, in kelvin.
    u_R : array_like or float
        Standard uncertainties of ``R``, in ohm (``0`` to neglect them).
    u_T : array_like or float
        Standard uncertainties of the reference temperatures, in kelvin.
    terms : int
        3 (classical form) or 4 (with the ``(ln R)**2`` term).

    Notes
    -----
    The response ``y = 1/T`` has ``u(y) = u(T) / T**2``; the stimulus
    ``x = ln R`` has ``u(x) = u(R) / R``. Both enter the effective variance.
    """
    R = np.asarray(R, dtype=float)
    T = np.asarray(T, dtype=float)
    if np.any(R <= 0) or np.any(T <= 0):
        raise ValueError("R and T must be positive (T in kelvin)")
    u_T = np.broadcast_to(np.asarray(u_T, dtype=float), T.shape)
    u_R = np.broadcast_to(np.asarray(u_R, dtype=float), R.shape)
    basis, dbasis = _sh_basis(terms)
    u_x = u_R / R if np.any(u_R > 0) else None
    fit = fit_linear_basis(np.log(R), 1.0 / T, basis, u_y=u_T / T**2, u_x=u_x,
                           dbasis=dbasis)
    return SteinhartHartFit(fit=fit, terms=terms)


@dataclass(frozen=True)
class SteinhartHartSelection:
    """Outcome of :func:`select_steinhart_hart`."""

    selected: SteinhartHartFit
    three_term: SteinhartHartFit
    four_term: SteinhartHartFit | None
    consistent: bool
    significance: float


def select_steinhart_hart(R, T, u_R, u_T, significance: float) -> SteinhartHartSelection:
    """Choose between the 3- and 4-term Steinhart-Hart equations by a rule
    fixed in advance.

    The 3-term equation is kept if it passes :func:`chi2_test` at
    ``significance``; otherwise the 4-term equation is fitted and selected.
    ``consistent`` tells whether the selected model passes the test.
    """
    three = fit_steinhart_hart(R, T, u_R, u_T, terms=3)
    if chi2_test(three.fit, significance):
        return SteinhartHartSelection(three, three, None, True, significance)
    four = fit_steinhart_hart(R, T, u_R, u_T, terms=4)
    return SteinhartHartSelection(four, three, four, chi2_test(four.fit, significance),
                                  significance)
