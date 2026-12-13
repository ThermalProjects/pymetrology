"""Propagation of distributions by the Monte Carlo method (JCGM 101:2008).

The probability distributions assigned to the input quantities are sampled
``M`` times, the measurement model is evaluated for every draw, and the
distribution of the output quantity is summarised by its mean, standard
deviation and a coverage interval (JCGM 101 clauses 5, 6 and 7). The result
can be compared with the law of propagation of uncertainty to decide whether
the GUM uncertainty framework is adequate for a model (JCGM 101 clause 8).

References
----------
JCGM 101:2008, Evaluation of measurement data - Supplement 1 to the "Guide to
the expression of uncertainty in measurement" - Propagation of distributions
using a Monte Carlo method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .evaluation import InputQuantity
from .propagation import UncertaintyBudget, _check_inputs, correlation_matrix

__all__ = [
    "GUMValidation",
    "MonteCarloResult",
    "monte_carlo",
    "numerical_tolerance",
    "sample_input",
    "validate_gum",
]

#: Number of trials suggested by JCGM 101 7.2.2 for a 95 % coverage interval.
DEFAULT_TRIALS = 1_000_000


def sample_input(q: InputQuantity, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``size`` values from the distribution assigned to ``q``.

    The distribution is scaled so that its standard deviation equals
    ``q.u`` and centred on ``q.value`` (JCGM 101 Table 1 and 6.4):

    - ``"normal"``: N(x, u**2) (6.4.7);
    - ``"rectangular"``: half-width ``a = sqrt(3) u`` (6.4.2);
    - ``"triangular"``: symmetric, half-width ``a = sqrt(6) u`` (6.4.5);
    - ``"arcsine"``: U-shaped, half-width ``a = sqrt(2) u`` (6.4.6);
    - ``"t"``: scaled and shifted t-distribution ``t_nu(x, u**2)`` with
      ``nu = q.dof``, assigned after a Type A evaluation (6.4.9.2). With infinite
      ``dof`` it is the normal distribution.

    For ``"t"`` the scale is ``u = s / sqrt(n)`` from
    :func:`pymetrology.type_a`, as JCGM 101 6.4.9.2 prescribes; the drawn values
    then have standard deviation ``u sqrt(nu / (nu - 2))``, larger than ``u``,
    and an infinite one for ``nu <= 2`` (JCGM 101 6.4.9.4).
    """
    x, u = q.value, q.u
    d = q.distribution
    if d == "normal" or (d == "t" and math.isinf(q.dof)):
        return x + u * rng.standard_normal(size)
    if d == "rectangular":
        a = math.sqrt(3.0) * u
        return rng.uniform(x - a, x + a, size)
    if d == "triangular":
        a = math.sqrt(6.0) * u
        return rng.triangular(x - a, x, x + a, size)
    if d == "arcsine":
        a = math.sqrt(2.0) * u
        return x + a * np.sin(2.0 * math.pi * rng.uniform(0.0, 1.0, size))
    if d == "t":
        return x + u * rng.standard_t(q.dof, size)
    raise ValueError(f"{q.name}: unsupported distribution {d!r}")


@dataclass(frozen=True)
class MonteCarloResult:
    """Summary of the output distribution (JCGM 101 clause 7).

    Attributes
    ----------
    value : float
        Estimate of the output quantity: the mean of the model values (7.6).
    u : float
        Standard uncertainty: their standard deviation (7.6).
    low, high : float
        End points of the coverage interval for ``coverage_probability``.
    coverage_probability : float
        Coverage probability of the interval.
    shortest : bool
        True for the shortest coverage interval (7.7.2), False for the
        probabilistically symmetric one (7.7.1).
    trials : int
        Number of Monte Carlo trials M.
    samples : ndarray or None
        The model values, kept when requested.
    """

    value: float
    u: float
    low: float
    high: float
    coverage_probability: float
    shortest: bool
    trials: int
    samples: np.ndarray | None = None

    def summary(self, unit: str = "") -> str:
        """Human-readable summary."""
        u_ = f" {unit}" if unit else ""
        kind = "shortest" if self.shortest else "probabilistically symmetric"
        p = 100 * self.coverage_probability
        return "\n".join([
            f"Monte Carlo method (JCGM 101), M = {self.trials}",
            f"y = {self.value:.10g}{u_}",
            f"u(y) = {self.u:.4g}{u_}",
            f"{p:g} % coverage interval ({kind}): "
            f"[{self.low:.6g}, {self.high:.6g}]{u_}",
        ])


def _coverage_interval(y_sorted: np.ndarray, p: float, shortest: bool):
    M = y_sorted.size
    q = int(p * M + 0.5)  # JCGM 101 7.7.1, number of values inside the interval
    if q < 1 or q >= M:
        raise ValueError("too few trials for the requested coverage probability")
    if not shortest:
        r = int((M - q) / 2 + 0.5)  # (1 - p) M / 2 rounded, 7.7.1
        r = max(r, 1)
        return float(y_sorted[r - 1]), float(y_sorted[r + q - 1])
    widths = y_sorted[q:] - y_sorted[: M - q]  # 7.7.2, all intervals of q values
    r = int(np.argmin(widths))
    return float(y_sorted[r]), float(y_sorted[r + q])


def monte_carlo(
    model: Callable[..., np.ndarray],
    inputs: Sequence[InputQuantity],
    trials: int = DEFAULT_TRIALS,
    coverage_probability: float = 0.95,
    shortest: bool = False,
    correlation: Mapping[tuple, float] | None = None,
    rng: np.random.Generator | int | None = None,
    keep_samples: bool = False,
) -> MonteCarloResult:
    """Propagate distributions through ``model`` by Monte Carlo (JCGM 101).

    Parameters
    ----------
    model : callable
        Measurement function. It is called once with one array of ``trials``
        draws per input (positional, in the order of ``inputs``), so it must
        be written with NumPy operations that act element-wise.
    inputs : sequence of InputQuantity
        Input quantities; each is sampled from its ``distribution``.
    trials : int
        Number of trials M. The default, 10**6, is the value JCGM 101 7.2.2
        suggests for a 95 % coverage interval.
    coverage_probability : float
        Coverage probability of the interval (default 0.95).
    shortest : bool
        Return the shortest coverage interval (JCGM 101 7.7.2) instead of the
        probabilistically symmetric one (7.7.1). Use it for asymmetric output
        distributions.
    correlation : mapping, optional
        Correlation coefficients between inputs (see
        :func:`pymetrology.correlation_matrix`). Correlated inputs are drawn
        from a joint multivariate Gaussian distribution (JCGM 101 6.4.8), so
        every correlated input must have the ``"normal"`` distribution.
    rng : numpy.random.Generator or int, optional
        Random number generator or seed, for reproducible results.
    keep_samples : bool
        Keep the model values in the result (memory: 8 M bytes).
    """
    inputs, names = _check_inputs(inputs)
    trials = int(trials)
    if trials < 1:
        raise ValueError("trials must be positive")
    p = float(coverage_probability)
    if not 0 < p < 1:
        raise ValueError("coverage_probability must be between 0 and 1")
    rng = np.random.default_rng(rng)

    draws = [None] * len(inputs)
    R = correlation_matrix(names, correlation)
    corr_idx = [i for i in range(len(inputs)) if np.any(R[i, np.arange(len(inputs)) != i])]
    if corr_idx:
        bad = [inputs[i].name for i in corr_idx if inputs[i].distribution != "normal"]
        if bad:
            raise ValueError("correlated inputs must have the 'normal' distribution "
                             f"(JCGM 101 6.4.8): {bad}")
        mu = np.array([inputs[i].value for i in corr_idx])
        u = np.array([inputs[i].u for i in corr_idx])
        cov = R[np.ix_(corr_idx, corr_idx)] * np.outer(u, u)
        joint = rng.multivariate_normal(mu, cov, size=trials, method="eigh")
        for k, i in enumerate(corr_idx):
            draws[i] = joint[:, k]
    for i, q in enumerate(inputs):
        if draws[i] is None:
            draws[i] = sample_input(q, trials, rng)

    y = np.asarray(model(*draws), dtype=float)
    if y.shape != (trials,):
        raise ValueError("model must return one value per trial; write it with "
                         "element-wise NumPy operations")
    if not np.all(np.isfinite(y)):
        raise ValueError("model returned non-finite values for some trials")
    ys = np.sort(y)
    low, high = _coverage_interval(ys, p, shortest)
    return MonteCarloResult(
        value=float(y.mean()), u=float(y.std(ddof=1)), low=low, high=high,
        coverage_probability=p, shortest=shortest, trials=trials,
        samples=y if keep_samples else None,
    )


@dataclass(frozen=True)
class GUMValidation:
    """Outcome of :func:`validate_gum` (JCGM 101 clause 8)."""

    passed: bool
    tolerance: float
    d_low: float
    d_high: float


def numerical_tolerance(u: float, significant_digits: int = 2) -> float:
    """Numerical tolerance of a standard uncertainty (JCGM 101 7.9.2).

    ``u`` is expressed as ``c x 10**l`` with ``c`` an integer of
    ``significant_digits`` digits; the tolerance is ``10**l / 2``.
    """
    u = float(u)
    if not u > 0:
        raise ValueError("u must be positive")
    n = int(significant_digits)
    if n < 1:
        raise ValueError("significant_digits must be at least 1")
    ell = math.floor(math.log10(u)) - (n - 1)
    return 0.5 * 10.0**ell


def validate_gum(
    budget: UncertaintyBudget,
    mc: MonteCarloResult,
    significant_digits: int = 2,
) -> GUMValidation:
    """Compare the GUM framework with the Monte Carlo method (JCGM 101 8.2).

    The GUM coverage interval ``y +/- U_p`` is validated when both end-point
    differences ``d_low = |y - U_p - y_low|`` and ``d_high = |y + U_p -
    y_high|`` are not larger than the numerical tolerance of ``u(y)`` stated
    with ``significant_digits`` significant digits.
    """
    _, U = budget.expanded(mc.coverage_probability)
    tol = numerical_tolerance(mc.u, significant_digits)
    d_low = abs(budget.value - U - mc.low)
    d_high = abs(budget.value + U - mc.high)
    return GUMValidation(passed=(d_low <= tol and d_high <= tol),
                         tolerance=tol, d_low=d_low, d_high=d_high)
