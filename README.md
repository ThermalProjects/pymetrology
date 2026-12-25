# pymetrology

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640937.svg)](https://doi.org/10.5281/zenodo.25640937)
[![PyPI](https://img.shields.io/pypi/v/pymetrology)](https://pypi.org/project/pymetrology/)

**GUM-compliant metrological characterisation of low-cost data acquisition chains.**

Created and maintained by **Miguel F. Ferrer Pareja** ([ORCID](https://orcid.org/0009-0000-7518-3583)), PhD candidate in the Doctoral Programme in Telecommunication Technologies and Computational Engineering, University Institute of Intelligent Systems and Numerical Applications in Engineering (SIANI), University of Las Palmas de Gran Canaria.

`pymetrology` turns raw readings from a sensor + microcontroller + ADC chain
(Arduino, ESP32, Raspberry Pi Pico, ...) into the figures a measurement needs
before it can be trusted: resolution, noise, effective number of bits,
calibration, sampling adequacy, drift and a GUM uncertainty budget.

> Status: alpha. Available modules: `adc`, `evaluation`, `propagation`,
> `montecarlo`, `calibration`, `thermistor` and `transfer`. Each function is verified against a worked
> example of the document it implements (see `tests/`).

## Installation

```bash
pip install pymetrology
```

From source:

```bash
git clone https://github.com/ThermalProjects/pymetrology
cd pymetrology
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import numpy as np
from pymetrology import characterize_noise, enob_sine, lsb

codes = np.loadtxt("static_codes.csv", dtype=int)   # constant input
print(characterize_noise(codes, bits=12, vref=3.3).summary())

v = np.loadtxt("sine_codes.csv") * lsb(3.3, 12)       # near full-scale sine
print(enob_sine(v, fs=5000, bits=12, vref=3.3).summary())
```

## Features

| Function | What it gives | Reference |
|---|---|---|
| `lsb`, `quantization_uncertainty` | LSB size; type B quantisation uncertainty (LSB/√12) | GUM 4.3.7 |
| `characterize_noise` | RMS and peak-to-peak noise, effective and noise-free resolution, type A uncertainty of the mean corrected for autocorrelation | GUM 4.2 |
| `code_histogram` | Code histogram and missing codes | IEEE 1241 |
| `enob_sine` | Four-parameter sine fit, SINAD and ENOB | IEEE 1057, IEEE 1241 |
| `type_a`, `type_b_*` | Type A and Type B standard uncertainties with degrees of freedom | GUM 4.2, 4.3, G.4.2 |
| `propagate` | Uncertainty budget by the law of propagation, uncorrelated or correlated inputs; Welch–Satterthwaite; expanded uncertainty | GUM 5.1, 5.2, G.4, G.6 |
| `propagate_multivariate` | Covariance and correlation of several output quantities | JCGM 102 6.2 |
| `monte_carlo`, `validate_gum` | Propagation of distributions, symmetric or shortest coverage intervals, validation of the GUM framework | JCGM 101 |
| `fit_linear_basis`, `chi2_test` | Calibration functions linear in their parameters with uncertainty in y or in x and y; chi-squared test; inverse evaluation | GUM H.3, ISO/TS 28037 |
| `fit_steinhart_hart`, `select_steinhart_hart` | Thermistor calibration (3- or 4-term Steinhart–Hart) with temperature uncertainty | Steinhart & Hart (1968) |
| `divider_ratio`, `ice_point_anchor`, `IcePointBetaCalibration` | NTC channel in a ratiometric divider anchored at the ice point (one or more runs), beta model, temperature with its uncertainty budget | GUM 4.2, 4.3.7, 5.1 |
| `transfer_offset` | Transfer calibration of a sensor against a calibrated reference: offset of paired readings, Type A with autocorrelation, budget | GUM 4.2, 5.1, F.2.2.1 |

### Verification

| Test file | Worked example |
|---|---|
| `test_gum_h1.py` | GUM H.1, end-gauge calibration |
| `test_gum_h2.py` | GUM H.2, simultaneous resistance and reactance (correlated inputs, several outputs) |
| `test_calibration.py` | GUM H.3, thermometer calibration; ISO/TS 28037 closed-form results |
| `test_montecarlo.py` | JCGM 101 9.2, additive model with normal and rectangular inputs |
| `test_thermistor.py` | Recovery of the beta model at the anchor and in range; analytic vs numeric sensitivities |
| `test_transfer.py` | Recovery of a known offset; quadrature of the budget; coverage of the Type A interval with correlated noise |

## Roadmap

- `sampling`: minimum sampling rate and anti-aliasing filter from the system dynamics
- `drift`: long-term drift and Allan deviation
- `report`: Markdown/HTML report for supplementary material

## Citation

If you use `pymetrology` in your research, please cite it using the metadata
in [`CITATION.cff`](CITATION.cff). The concept DOI
[10.5281/zenodo.25640937](https://doi.org/10.5281/zenodo.25640937) always
resolves to the latest version; version 0.2.0 is
[10.5281/zenodo.25640938](https://doi.org/10.5281/zenodo.25640938).

## License

MIT
