"""Transfer calibration of a sensor against a calibrated reference.

A device under test (DUT) is compared with a reference channel whose
uncertainty is already known, while both observe the same quantity (for
example an ambient temperature sensor and a calibrated thermistor at rest in
the same enclosure). The correction is the offset

    delta = statistic(reference - device),

so that the corrected DUT reading is ``device + delta``.

Its standard uncertainty combines in quadrature (GUM 5.1.2, all sensitivity
coefficients equal to one):

* the Type A uncertainty of the statistic of the paired differences, with
  the AR(1) effective sample size, because consecutive readings of an
  acquisition chain are correlated. For the median the asymptotic factor
  sqrt(pi/2) of a normal sample is applied;
* the standard uncertainty of the reference at the comparison point;
* optionally, the resolution of the DUT reading (rectangular, half-width
  of half a digit, GUM F.2.2.1).

The result is valid at the comparison point. Drift of the DUT after the
comparison and a temperature dependence of the offset are not included and
must be evaluated separately when the correction is applied elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .adc import effective_sample_size
from .evaluation import InputQuantity
from .propagation import UncertaintyBudget, propagate

_ESTIMATORS = ("median", "mean")


@dataclass(frozen=True)
class TransferOffset:
    """Result of :func:`transfer_offset`.

    Attributes
    ----------
    offset : float
        Correction to add to the DUT readings.
    budget : UncertaintyBudget
        Uncertainty budget of the offset.
    n : int
        Number of paired readings.
    n_eff : float
        AR(1) effective sample size of the differences.
    q1, q3 : float
        First and third quartiles of the differences.
    estimator : str
        ``"median"`` or ``"mean"``.
    """

    offset: float
    budget: UncertaintyBudget
    n: int
    n_eff: float
    q1: float
    q3: float
    estimator: str

    @property
    def u(self) -> float:
        """Standard uncertainty of the offset."""
        return self.budget.uc

    def expanded(self, coverage_probability: float = 0.95):
        """``(k, U)`` of the offset, see :meth:`UncertaintyBudget.expanded`."""
        return self.budget.expanded(coverage_probability)


def transfer_offset(
    reference,
    device,
    u_reference: float,
    dof_reference: float = math.inf,
    resolution: float = 0.0,
    estimator: str = "median",
) -> TransferOffset:
    """Offset of a device against a calibrated reference, with its budget.

    Parameters
    ----------
    reference, device : array_like
        Paired readings of the reference and of the DUT, same length, same
        unit, taken while both observe the same quantity.
    u_reference : float
        Standard uncertainty of the reference at the comparison point.
    dof_reference : float
        Degrees of freedom of ``u_reference``.
    resolution : float
        Resolution (digit) of the DUT reading; 0 to omit the term.
    estimator : str
        ``"median"`` (robust to isolated outliers, default) or ``"mean"``.
        The estimator must be fixed before the data are seen.
    """
    if estimator not in _ESTIMATORS:
        raise ValueError(f"estimator must be one of {_ESTIMATORS}")
    r = np.asarray(reference, dtype=float)
    d_ = np.asarray(device, dtype=float)
    if r.shape != d_.shape or r.ndim != 1:
        raise ValueError("reference and device must be 1-D arrays of equal length")
    if r.size < 3:
        raise ValueError("at least 3 paired readings are needed")
    if not (u_reference >= 0 and resolution >= 0):
        raise ValueError("u_reference and resolution must be non-negative")
    diff = r - d_
    if not np.all(np.isfinite(diff)):
        raise ValueError("readings must be finite")
    n = diff.size
    n_eff = effective_sample_size(diff)
    s = float(diff.std(ddof=1))
    if estimator == "median":
        value = float(np.median(diff))
        u_a = math.sqrt(math.pi / 2.0) * s / math.sqrt(n_eff)
    else:
        value = float(diff.mean())
        u_a = s / math.sqrt(n_eff)
    inputs = [
        InputQuantity("d_obs", value, u_a, dof=max(n_eff - 1.0, 1.0),
                      method=f"Type A, {estimator} of differences, AR(1) n_eff",
                      distribution="t"),
        InputQuantity("delta_ref", 0.0, u_reference, dof=dof_reference,
                      method="calibration of the reference"),
    ]
    if resolution > 0:
        inputs.append(InputQuantity("delta_res", 0.0, resolution / 2.0 / math.sqrt(3.0),
                                    method="DUT resolution, rectangular",
                                    distribution="rectangular"))
    names = [q.name for q in inputs]
    budget = propagate(lambda *x: sum(x), inputs,
                       sensitivities={k: 1.0 for k in names})
    q1, q3 = (float(v) for v in np.percentile(diff, [25, 75]))
    return TransferOffset(offset=value, budget=budget, n=n, n_eff=n_eff,
                          q1=q1, q3=q3, estimator=estimator)
