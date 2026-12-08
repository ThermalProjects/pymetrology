# pymetrology

**GUM-compliant metrological characterisation of low-cost data acquisition chains.**

Created and maintained by **Miguel F. Ferrer Pareja** ([ORCID](https://orcid.org/0009-0000-7518-3583)), PhD candidate in the Doctoral Programme in Telecommunication Technologies and Computational Engineering, University Institute of Intelligent Systems and Numerical Applications in Engineering (SIANI), University of Las Palmas de Gran Canaria.

`pymetrology` turns raw readings from a sensor + microcontroller + ADC chain
(Arduino, ESP32, Raspberry Pi Pico, ...) into the figures a measurement needs
before it can be trusted: resolution, noise, effective number of bits,
calibration, sampling adequacy, drift and a GUM uncertainty budget.

> Status: alpha (v0.1). Only the `adc` module is available.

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

## Features (v0.1)

| Function | What it gives | Reference |
|---|---|---|
| `lsb`, `quantization_uncertainty` | LSB size; type B quantisation uncertainty (LSB/√12) | GUM 4.3.7 |
| `characterize_noise` | RMS and peak-to-peak noise, effective and noise-free resolution, type A uncertainty of the mean corrected for autocorrelation | GUM 4.2 |
| `code_histogram` | Code histogram and missing codes | IEEE 1241 |
| `enob_sine` | Four-parameter sine fit, SINAD and ENOB | IEEE 1057, IEEE 1241 |

## Roadmap

- `calibration`: calibration against a certified reference, with uncertainty in both axes
- `sampling`: minimum sampling rate and anti-aliasing filter from the system dynamics
- `drift`: long-term drift and Allan deviation
- `uncertainty`: full GUM uncertainty budget per measurand
- `report`: Markdown/HTML report for supplementary material

## Citation

If you use `pymetrology` in your research, please cite it using the metadata
in [`CITATION.cff`](CITATION.cff).

## License

MIT
