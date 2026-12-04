"""pymetrology: GUM-compliant metrological characterisation of low-cost
data acquisition chains.

Modules
-------
adc
    Resolution, quantisation uncertainty, static noise and dynamic (sine-fit)
    ENOB of analogue-to-digital converters.

Planned: calibration, sampling, drift, uncertainty, report.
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

__version__ = "0.1.0"

__all__ = [
    "NoiseReport",
    "SineFitReport",
    "characterize_noise",
    "code_histogram",
    "effective_sample_size",
    "enob_sine",
    "lsb",
    "quantization_uncertainty",
    "__version__",
]
