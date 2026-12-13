# Design note: uncertainty core and calibration

Author: Miguel F. Ferrer Pareja. Status: adopted (December 2026).

This note records the design decisions of the `evaluation`, `propagation`,
`montecarlo` and `calibration` modules, and the reason for each one. Every
decision follows a published method; where a choice is left to the user, the
function requires it as an argument instead of hiding a default.

## 1. Input quantities

- An `InputQuantity` carries the estimate, the standard uncertainty, the
  degrees of freedom and the probability distribution assigned to it.
- The law of propagation uses only the estimate, the standard uncertainty and
  the degrees of freedom (GUM 5.1). The distribution is used only by the Monte
  Carlo method (JCGM 101 Table 1).
- Type A evaluations are assigned the scaled and shifted t-distribution with
  `n - 1` degrees of freedom (JCGM 101 6.4.9). Type B evaluations are assigned
  the distribution they were evaluated from (rectangular, triangular, arcsine,
  normal).
- Consecutive readings of an acquisition chain are often autocorrelated, which
  the GUM does not assume (GUM 4.2.7). `type_a(..., correct_autocorrelation=True)`
  replaces `n` by the effective number of independent observations under an
  AR(1) model, both in `s / sqrt(n)` and in the degrees of freedom.

## 2. Law of propagation

- First-order law of propagation, with covariance terms when correlations are
  given (GUM 5.1.2, 5.2.2). Several output quantities are handled with the
  matrix form of JCGM 102 6.2.
- Sensitivity coefficients are analytical when the user gives them, otherwise
  central differences with Richardson extrapolation, with a step scaled to the
  standard uncertainty of each input.
- Effective degrees of freedom by Welch–Satterthwaite (GUM G.4.1). The formula
  is defined for independent inputs; with correlated inputs the value is kept
  as an approximation and the docstring says so.
- The coverage factor is `t_p(nu_eff)`, with `nu_eff` truncated to the next
  lower integer by default, as in the GUM worked examples (GUM G.4.1, note).

## 3. Monte Carlo method

- Default number of trials: 10^6, the value JCGM 101 7.2.2 suggests for a 95 %
  coverage interval. The adaptive procedure of JCGM 101 7.9 is not
  implemented yet.
- Coverage intervals: probabilistically symmetric by default (JCGM 101 7.7.1),
  shortest on request (7.7.2) for asymmetric output distributions.
- Correlated inputs are drawn from a joint multivariate Gaussian distribution
  (JCGM 101 6.4.8). Correlations between non-Gaussian inputs are refused,
  because a correlation coefficient alone does not define their joint
  distribution.
- Validation of the GUM framework: the end-point differences of the coverage
  intervals are compared with the numerical tolerance of `u(y)` stated with a
  user-chosen number of significant digits (JCGM 101 7.9.2, 8.2).

## 4. Calibration functions

### 4.1 One estimator for linear-in-parameter models

A calibration function `y = sum_k p_k f_k(x)` is linear in its parameters even
when the basis functions are not linear in `x`. The straight line of ISO/TS
28037 (`f = 1, x`) and the Steinhart–Hart equation (`1/T` against `ln R`) are
both of this form. One least-squares estimator therefore covers them, with a
closed-form parameter covariance, no starting values and no local minima.

- No stated uncertainties: ordinary least squares, covariance scaled by the
  residual variance, `n - p` degrees of freedom (GUM H.3).
- Uncertainty in `y` only: weighted least squares (ISO/TS 28037 clause 6).
- Uncertainty in `x` and `y`: weighted least squares with the effective
  variance `u_eff^2 = u(y)^2 + (dy/dx)^2 u(x)^2`, iterated until the
  parameters converge (Orear 1982). For the straight line this approximates
  the generalized distance regression of ISO/TS 28037 clause 7 when `u(x)` is
  small compared with the range of `x`.

### 4.2 Steinhart–Hart thermistor calibration

- The model is fitted as `1/T = a + b L + c L^3` with `L = ln R`, `T` in
  kelvin. The response has `u(1/T) = u(T) / T^2` and the stimulus
  `u(L) = u(R) / R`; both enter the effective variance, because the reference
  thermometer and the resistance measurement both have uncertainty.
- Number of terms, by a rule fixed before the data are seen: fit the classical
  3-term equation and apply the chi-squared test of ISO/TS 28037 6.3 at a
  significance level stated by the user. Only if the test rejects it is the
  `L^2` term added (`select_steinhart_hart`). The significance level is a
  required argument; ISO/TS 28037 uses 0.05.
- The temperature computed from a new resistance reading combines the
  calibration covariance and the uncertainty of that reading.
- Cross-check: a non-linear orthogonal distance regression is to be run once
  on the real calibration data and reported if it disagrees with the linear
  fit by more than their uncertainties.

### 4.3 Inverse evaluation

For a new response `y0` with `u(y0)`, the stimulus `x0` solves `f(x0) = y0`
inside the calibrated range only, and
`u(x0)^2 = (u(y0)^2 + g^T C g) / (dy/dx)^2`, the generalization of ISO/TS
28037 6.4.

## 5. Verification

| Module | Verified against |
|---|---|
| `evaluation`, `propagation` | GUM H.1 (end gauge) |
| `propagation` (correlated, multivariate) | GUM H.2 (resistance and reactance) |
| `calibration` | GUM H.3 (thermometer); ISO/TS 28037 closed-form straight-line results; data generated from known Steinhart–Hart coefficients |
| `montecarlo` | JCGM 101 9.2.2 and 9.2.3 (additive model) |

## References

- JCGM 100:2008. Evaluation of measurement data — Guide to the expression of
  uncertainty in measurement.
- JCGM 101:2008. Supplement 1 to the GUM — Propagation of distributions using
  a Monte Carlo method.
- JCGM 102:2011. Supplement 2 to the GUM — Extension to any number of output
  quantities.
- ISO/TS 28037:2010. Determination and use of straight-line calibration
  functions.
- J. Orear (1982). Least squares when both variables have uncertainties.
  American Journal of Physics 50, 912.
- J. S. Steinhart, S. R. Hart (1968). Calibration curves for thermistors.
  Deep-Sea Research 15, 497–503.
