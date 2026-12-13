"""Propagation of uncertainty with the law of propagation (GUM, clauses 5 and 6).

For a measurement model ``Y = f(X_1, ..., X_N)`` with uncorrelated inputs, the
combined standard uncertainty is ``u_c(y)**2 = sum (c_i u(x_i))**2`` with
sensitivity coefficients ``c_i = df/dx_i`` (GUM 5.1.2). The effective degrees
of freedom follow from the Welch-Satterthwaite formula (GUM G.4.1) and the
coverage factor from the t-distribution (GUM G.6).

References
----------
JCGM 100:2008 (GUM), clauses 5.1, 5.2, 6.2, 6.3, G.4 and G.6.
JCGM 102:2011, Evaluation of measurement data - Supplement 2 to the GUM:
Extension to any number of output quantities, clause 6.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from .evaluation import InputQuantity

__all__ = [
    "BudgetRow",
    "UncertaintyBudget",
    "propagate",
    "welch_satterthwaite",
    "coverage_factor",
    "correlation_matrix",
    "MultivariateResult",
    "propagate_multivariate",
]


def welch_satterthwaite(contributions: Sequence[float], dofs: Sequence[float]) -> float:
    """Effective degrees of freedom (GUM G.4.1, eq. G.2b).

    ``nu_eff = u_c**4 / sum(u_i**4 / nu_i)``, with ``u_i = |c_i| u(x_i)`` the
    contributions to the combined standard uncertainty. Terms with infinite
    degrees of freedom add nothing to the denominator. Returns ``math.inf``
    when every contribution has infinite degrees of freedom. The value is not
    truncated; see :meth:`UncertaintyBudget.expanded`.
    """
    if len(contributions) != len(dofs):
        raise ValueError("contributions and dofs must have the same length")
    uc2 = sum(float(u) ** 2 for u in contributions)
    denom = sum(float(u) ** 4 / float(nu) for u, nu in zip(contributions, dofs)
                if math.isfinite(nu) and u != 0)
    if denom == 0:
        return math.inf
    return uc2**2 / denom


def coverage_factor(dof: float, coverage_probability: float = 0.95) -> float:
    """Coverage factor ``k = t_p(nu)`` from the t-distribution (GUM G.6.4).

    For infinite degrees of freedom it is the normal quantile (1.96 for
    p = 0.95).
    """
    p = float(coverage_probability)
    if not 0 < p < 1:
        raise ValueError("coverage_probability must be between 0 and 1")
    q = 0.5 + p / 2
    if math.isinf(dof):
        return float(stats.norm.ppf(q))
    if not dof > 0:
        raise ValueError("dof must be positive")
    return float(stats.t.ppf(q, dof))


@dataclass(frozen=True)
class BudgetRow:
    """One line of an uncertainty budget (GUM Table H.1 layout)."""

    name: str
    value: float
    u: float
    sensitivity: float
    contribution: float
    dof: float
    variance_share: float
    method: str


@dataclass(frozen=True)
class UncertaintyBudget:
    """Result of :func:`propagate`: estimate, budget and combined uncertainty."""

    value: float
    uc: float
    dof_eff: float
    rows: tuple

    def expanded(self, coverage_probability: float = 0.95, truncate_dof: bool = True):
        """Expanded uncertainty ``U = k u_c`` (GUM 6.2, G.6.4).

        Parameters
        ----------
        coverage_probability : float
            Coverage probability p (default 0.95).
        truncate_dof : bool
            Truncate ``nu_eff`` to the next lower integer before looking up
            ``t_p`` (GUM G.4.1, note), as in the GUM worked examples.

        Returns
        -------
        (k, U) : tuple of float
        """
        nu = self.dof_eff
        if truncate_dof and math.isfinite(nu):
            nu = max(math.floor(nu), 1)
        k = coverage_factor(nu, coverage_probability)
        return k, k * self.uc

    def summary(self, unit: str = "") -> str:
        """Human-readable budget table."""
        u_ = f" {unit}" if unit else ""
        head = f"{'Input':<12}{'Estimate':>16}{'u(x_i)':>13}{'c_i':>13}" \
               f"{'|c_i|u(x_i)':>14}{'nu_i':>8}{'% var':>8}"
        lines = ["Uncertainty budget (GUM law of propagation)", head, "-" * len(head)]
        for r in self.rows:
            nu = "inf" if math.isinf(r.dof) else f"{r.dof:.1f}"
            lines.append(f"{r.name:<12}{r.value:>16.8g}{r.u:>13.4g}{r.sensitivity:>13.4g}"
                         f"{r.contribution:>14.4g}{nu:>8}{100 * r.variance_share:>8.1f}")
        k, U = self.expanded()
        nu = "inf" if math.isinf(self.dof_eff) else f"{self.dof_eff:.1f}"
        lines += ["-" * len(head),
                  f"y = {self.value:.10g}{u_}",
                  f"u_c(y) = {self.uc:.4g}{u_},  nu_eff = {nu}",
                  f"U(95 %) = {U:.4g}{u_}  (k = {k:.3f})"]
        return "\n".join(lines)


def _numeric_sensitivity(model, values, i, x, u):
    """Derivative of ``model`` with respect to input ``i``.

    Central differences with Richardson extrapolation (truncation error
    O(h**4)). The step is scaled to the standard uncertainty u(x_i), so that
    the change in y stays well above round-off even when y is large compared
    with the contribution of x_i; inputs with u = 0 use a step relative to x_i.
    """
    h = 1e-1 * u if u > 0 else 1e-6 * max(abs(x), 1.0)

    def d(step):
        up = list(values)
        dn = list(values)
        up[i] = x + step
        dn[i] = x - step
        return (model(*up) - model(*dn)) / (2 * step)

    return (4 * d(h / 2) - d(h)) / 3


def _check_inputs(inputs):
    inputs = list(inputs)
    if not inputs:
        raise ValueError("at least one input quantity is required")
    names = [q.name for q in inputs]
    if len(set(names)) != len(names):
        raise ValueError("input names must be unique")
    return inputs, names


def correlation_matrix(
    names: Sequence[str],
    correlation: Mapping[tuple, float] | None = None,
) -> np.ndarray:
    """Correlation matrix of the inputs from pairwise coefficients.

    Parameters
    ----------
    names : sequence of str
        Input names, in the order of the matrix rows.
    correlation : mapping, optional
        Correlation coefficients ``r(x_i, x_j)`` keyed by name pairs
        ``(name_i, name_j)``; the order within a pair does not matter.
        Pairs not given are uncorrelated.

    Raises
    ------
    ValueError
        If a name is unknown, a coefficient lies outside [-1, 1], a pair is
        given twice with different values, or the matrix is not positive
        semi-definite (it would not be a valid correlation matrix).
    """
    names = list(names)
    idx = {n: k for k, n in enumerate(names)}
    R = np.eye(len(names))
    for pair, r in dict(correlation or {}).items():
        a, b = pair
        if a not in idx or b not in idx:
            raise ValueError(f"correlation given for unknown inputs: {pair}")
        if a == b:
            raise ValueError(f"correlation of {a!r} with itself is 1 by definition")
        r = float(r)
        if not -1.0 <= r <= 1.0:
            raise ValueError(f"correlation {pair} must lie in [-1, 1]")
        i, j = idx[a], idx[b]
        if R[i, j] != 0.0 and R[i, j] != r:
            raise ValueError(f"conflicting coefficients given for {pair}")
        R[i, j] = R[j, i] = r
    if np.linalg.eigvalsh(R).min() < -1e-12:
        raise ValueError("correlation coefficients do not form a positive "
                         "semi-definite matrix")
    return R


def _sensitivities(model, inputs, names, sens):
    unknown = set(sens) - set(names)
    if unknown:
        raise ValueError(f"sensitivities given for unknown inputs: {sorted(unknown)}")
    values = [q.value for q in inputs]
    cols = []
    for i, q in enumerate(inputs):
        if q.name in sens:
            cols.append(np.atleast_1d(np.asarray(sens[q.name], dtype=float)))
        else:
            cols.append(np.atleast_1d(np.asarray(
                _numeric_sensitivity(model, values, i, q.value, q.u), dtype=float)))
    return np.column_stack(cols)


def propagate(
    model: Callable[..., float],
    inputs: Sequence[InputQuantity],
    sensitivities: Mapping[str, float] | None = None,
    correlation: Mapping[tuple, float] | None = None,
) -> UncertaintyBudget:
    """Combined standard uncertainty by the law of propagation (GUM 5.1, 5.2).

    Parameters
    ----------
    model : callable
        Measurement function ``f(x_1, ..., x_N)``, called with the input
        estimates as positional arguments in the order of ``inputs``.
    inputs : sequence of InputQuantity
        Input quantities.
    sensitivities : mapping, optional
        Analytical sensitivity coefficients by input name. Inputs not listed
        are differentiated numerically (central differences).
    correlation : mapping, optional
        Correlation coefficients ``r(x_i, x_j)`` keyed by name pairs (see
        :func:`correlation_matrix`). Without it the inputs are uncorrelated
        (GUM 5.1.2); with it the covariance terms of GUM 5.2.2, eq. (16),
        are included.

    Notes
    -----
    This is the first-order law of propagation (GUM 5.1.2, 5.2.2). For
    strongly non-linear models the higher-order terms of GUM 5.1.2, note, or
    the Monte Carlo method of JCGM 101 (:func:`pymetrology.monte_carlo`)
    should be considered.

    With correlated inputs, ``variance_share`` holds only the squared
    contribution of each input and the shares need not add to one, because
    the covariance terms are not attributed to single inputs. The
    Welch-Satterthwaite formula (GUM G.4.1) is defined for independent
    inputs; with correlated inputs ``dof_eff`` is still computed from the
    individual contributions and should be read as an approximation.
    """
    inputs, names = _check_inputs(inputs)
    values = [q.value for q in inputs]
    y = float(model(*values))
    cs = _sensitivities(model, inputs, names, dict(sensitivities or {}))[0]
    u = np.array([q.u for q in inputs])
    R = correlation_matrix(names, correlation)
    cu = cs * u
    var = float(cu @ R @ cu)
    uc = math.sqrt(max(var, 0.0))
    contrib = [abs(float(v)) for v in cu]
    dof_eff = welch_satterthwaite(contrib, [q.dof for q in inputs])
    rows = tuple(
        BudgetRow(name=q.name, value=q.value, u=q.u, sensitivity=float(c),
                  contribution=ci, dof=q.dof,
                  variance_share=(ci**2 / var if var > 0 else 0.0),
                  method=q.method)
        for q, c, ci in zip(inputs, cs, contrib)
    )
    return UncertaintyBudget(value=y, uc=uc, dof_eff=dof_eff, rows=rows)


@dataclass(frozen=True)
class MultivariateResult:
    """Result of :func:`propagate_multivariate`.

    Attributes
    ----------
    values : ndarray
        Estimates of the output quantities.
    covariance : ndarray
        Covariance matrix of the output estimates (JCGM 102:2011, 6.2.1.3).
    jacobian : ndarray
        Sensitivity matrix, one row per output and one column per input.
    """

    values: np.ndarray
    covariance: np.ndarray
    jacobian: np.ndarray

    @property
    def u(self) -> np.ndarray:
        """Standard uncertainties of the output estimates."""
        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))

    @property
    def correlation(self) -> np.ndarray:
        """Correlation matrix of the output estimates (GUM F.1.2.3)."""
        u = self.u
        with np.errstate(invalid="ignore", divide="ignore"):
            r = self.covariance / np.outer(u, u)
        r[~np.isfinite(r)] = 0.0
        np.fill_diagonal(r, 1.0)
        return r


def propagate_multivariate(
    model: Callable[..., Sequence[float]],
    inputs: Sequence[InputQuantity],
    correlation: Mapping[tuple, float] | None = None,
) -> MultivariateResult:
    """Law of propagation for several output quantities (JCGM 102:2011, 6.2).

    ``U_y = C_x U_x C_x^T``, with ``C_x`` the sensitivity (Jacobian) matrix
    and ``U_x`` the input covariance matrix. Used, for example, for the
    simultaneous resistance and reactance measurement of GUM H.2, where the
    outputs share inputs and are therefore correlated.

    Parameters
    ----------
    model : callable
        Function of the input estimates (positional, in the order of
        ``inputs``) that returns a sequence of output values.
    inputs : sequence of InputQuantity
        Input quantities.
    correlation : mapping, optional
        Input correlation coefficients (see :func:`correlation_matrix`).
    """
    inputs, names = _check_inputs(inputs)
    values = np.atleast_1d(np.asarray(model(*[q.value for q in inputs]), dtype=float))
    J = _sensitivities(model, inputs, names, {})
    u = np.array([q.u for q in inputs])
    Ux = correlation_matrix(names, correlation) * np.outer(u, u)
    return MultivariateResult(values=values, covariance=J @ Ux @ J.T, jacobian=J)
