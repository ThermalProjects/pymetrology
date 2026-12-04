"""Example: static noise and ENOB of a 12-bit ADC (e.g. Arduino Nano 33 IoT).

Replace the synthetic data with your own readings:

* Static test: short the analogue input (or connect a stable reference)
  and log a few thousand raw codes with analogReadResolution(12).
* Dynamic test: feed a near full-scale sine from a function generator
  and log the codes together with the sampling frequency.
"""

import numpy as np

from pymetrology import characterize_noise, enob_sine, lsb

BITS = 12
VREF = 3.3
FS = 5_000.0

rng = np.random.default_rng(0)
q = lsb(VREF, BITS)

# --- Static test (replace with np.loadtxt("static_codes.csv")) -------------
v_static = 1.20 + rng.normal(0, 2.5 * q, 5000)
codes_static = np.clip(np.round(v_static / q), 0, 2**BITS - 1).astype(int)
print(characterize_noise(codes_static, BITS, VREF).summary())
print()

# --- Dynamic test (replace with your logged sine) --------------------------
t = np.arange(10000) / FS
v_sine = VREF / 2 + 0.48 * VREF * np.sin(2 * np.pi * 23.17 * t)
v_sine += rng.normal(0, 2.5 * q, t.size)
codes_sine = np.clip(np.round(v_sine / q), 0, 2**BITS - 1).astype(int)
print(enob_sine(codes_sine * q, FS, BITS, VREF).summary())
