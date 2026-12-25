"""pymetrology: GUM-compliant metrological characterisation of low-cost
data acquisition chains.

Modules
-------
adc
    Resolution, quantisation uncertainty, static noise and dynamic (sine-fit)
    ENOB of analogue-to-digital converters.

evaluation
    Type A and Type B evaluation of standard uncertainty (GUM 4.2, 4.3).
propagation
    Law of propagation of uncertainty for uncorrelated and correlated inputs
    and for several output quantities, Welch-Satterthwaite effective degrees
    of freedom and expanded uncertainty (GUM 5.1, 5.2, G.4, G.6; JCGM 102).
montecarlo
    Propagation of distributions by the Monte Carlo method, coverage
    intervals and validation of the GUM framework (JCGM 101).
calibration
    Least-squares calibration functions linear in their parameters, with
    uncertainty in y or in x and y, chi-squared test and inverse evaluation
    (GUM H.3, ISO/TS 28037); Steinhart-Hart thermistor calibration.
thermistor
    NTC thermistor channels read through a ratiometric divider and anchored
    at the ice point, with a beta model and its uncertainty budget.
transfer
    Transfer calibration of a sensor against a calibrated reference
    (offset of paired readings with its uncertainty budget).

Planned: drift (Allan deviation), sampling, report.
"""

from .adc import (
    NoiseReport,
    SineFitReport,
    characterize_noise,
    code_histogram,
    effective_sample_size,
    enob_sine,
    lsb,
    quantization_uncertainty,
)
from .evaluation import (
    InputQuantity,
    dof_from_relative_uncertainty,
    type_a,
    type_b_normal,
    type_b_rectangular,
    type_b_triangular,
    type_b_u_shaped,
)
from .propagation import (
    BudgetRow,
    MultivariateResult,
    UncertaintyBudget,
    correlation_matrix,
    coverage_factor,
    propagate,
    propagate_multivariate,
    welch_satterthwaite,
)
from .montecarlo import (
    GUMValidation,
    MonteCarloResult,
    monte_carlo,
    numerical_tolerance,
    sample_input,
    validate_gum,
)
from .calibration import (
    LinearBasisFit,
    SteinhartHartFit,
    chi2_test,
    fit_linear_basis,
    fit_steinhart_hart,
    select_steinhart_hart,
    straight_line_basis,
)
from .thermistor import (
    T0_ICE,
    IcePointAnchor,
    IcePointBetaCalibration,
    divider_ratio,
    ice_point_anchor,
)
from .transfer import TransferOffset, transfer_offset

__version__ = "0.2.0"

__all__ = [
    "NoiseReport",
    "SineFitReport",
    "characterize_noise",
    "code_histogram",
    "effective_sample_size",
    "enob_sine",
    "lsb",
    "quantization_uncertainty",
    "InputQuantity",
    "dof_from_relative_uncertainty",
    "type_a",
    "type_b_normal",
    "type_b_rectangular",
    "type_b_triangular",
    "type_b_u_shaped",
    "BudgetRow",
    "UncertaintyBudget",
    "coverage_factor",
    "propagate",
    "welch_satterthwaite",
    "MultivariateResult",
    "correlation_matrix",
    "propagate_multivariate",
    "GUMValidation",
    "MonteCarloResult",
    "monte_carlo",
    "numerical_tolerance",
    "sample_input",
    "validate_gum",
    "LinearBasisFit",
    "SteinhartHartFit",
    "chi2_test",
    "fit_linear_basis",
    "fit_steinhart_hart",
    "select_steinhart_hart",
    "straight_line_basis",
    "T0_ICE",
    "IcePointAnchor",
    "IcePointBetaCalibration",
    "divider_ratio",
    "ice_point_anchor",
    "TransferOffset",
    "transfer_offset",
    "__version__",
]
