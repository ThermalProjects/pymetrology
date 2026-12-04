"""Characterisation of analogue-to-digital converters (ADC).

Static tests use repeated readings with a constant input (shorted input or
stable reference). Dynamic tests use a sampled sine wave and the four-parameter
sine fit of IEEE Std 1057 / IEEE Std 1241.

Conventions
-----------
* ``codes`` are raw integer ADC outputs (0 ... 2**bits - 1).
* ``vref`` is the full-scale span in volts, so 1 LSB = vref / 2**bits.
* Standard uncertainties follow the GUM (JCGM 100:2008): type B for
  quantisation (rectangular distribution), type A for repeated readings.

References
----------
JCGM 100:2008, Evaluation of measurement data - Guide to the expression of
uncertainty in measurement.
IEEE Std 1241-2010, Terminology and Test Methods for Analog-to-Digital
Converters.
IEEE Std 1057-2017, Standard for Digitizing Waveform Recorders.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "lsb",
    "quantization_uncertainty",
    "effective_sample_size",
    "NoiseReport",
    "characterize_noise",
    "code_histogram",
    "SineFitReport",
    "enob_sine",
]


# ---------------------------------------------------------------------------
# Resolution and quantisation
# ---------------------------------------------------------------------------
def lsb(vref: float, bits: int) -> float:
    """Size of one least significant bit, in volts: ``vref / 2**bits``."""
    if bits <= 0:
        raise ValueError("bits must be a positive integer")
    if vref <= 0:
        raise ValueError("vref must be positive")
    return vref / 2**bits


def quantization_uncertainty(vref: float, bits: int) -> float:
    """Standard uncertainty due to quantisation, in volts.

    Type B evaluation with a rectangular distribution of full width 1 LSB
    (GUM 4.3.7): ``u = LSB / sqrt(12)``.
    """
    return lsb(vref, bits) / np.sqrt(12.0)


# ---------------------------------------------------------------------------
# Static noise
# ---------------------------------------------------------------------------
def effective_sample_size(x: np.ndarray) -> float:
    """Effective number of independent samples under an AR(1) model.

    Consecutive readings of a real acquisition chain are often correlated
    (filtering, slow drift, mains pickup). Using ``n`` instead of ``n_eff``
    in ``s / sqrt(n)`` underestimates the type A uncertainty of the mean.

    ``n_eff = n * (1 - r1) / (1 + r1)``, with ``r1`` the lag-1
    autocorrelation, clipped to ``[1, n]``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return float(n)
    d = x - x.mean()
    denom = np.dot(d, d)
    if denom == 0.0:
        return float(n)
    r1 = np.dot(d[:-1], d[1:]) / denom
    n_eff = n * (1.0 - r1) / (1.0 + r1)
    return float(np.clip(n_eff, 1.0, n))


@dataclass(frozen=True)
class NoiseReport:
    """Result of :func:`characterize_noise`. Voltages in volts, codes in LSB."""

    n: int
    bits: int
    vref: float
    lsb: float
    mean_code: float
    std_code: float
    peak_to_peak_code: int
    mean_voltage: float
    rms_noise_voltage: float
    effective_resolution_bits: float
    noise_free_bits: float
    n_eff: float
    u_mean_voltage: float
    u_quantization_voltage: float
    warnings: tuple = field(default_factory=tuple)

    def summary(self) -> str:
        """Human-readable summary of the report."""
        lines = [
            f"ADC static noise ({self.bits}-bit, Vref = {self.vref:g} V, n = {self.n})",
            f"  LSB                        : {self.lsb * 1e3:.4f} mV",
            f"  Mean                       : {self.mean_code:.3f} LSB = {self.mean_voltage:.6f} V",
            f"  RMS noise                  : {self.std_code:.3f} LSB = {self.rms_noise_voltage * 1e3:.4f} mV",
            f"  Peak-to-peak noise         : {self.peak_to_peak_code} LSB",
            f"  Effective resolution       : {self.effective_resolution_bits:.2f} bits",
            f"  Noise-free resolution      : {self.noise_free_bits:.2f} bits",
            f"  Effective sample size      : {self.n_eff:.1f} of {self.n}",
            f"  u(mean), type A            : {self.u_mean_voltage * 1e3:.4f} mV",
            f"  u(quantisation), type B    : {self.u_quantization_voltage * 1e3:.4f} mV",
        ]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def characterize_noise(codes, bits: int, vref: float) -> NoiseReport:
    """Static noise of an ADC channel from repeated readings at constant input.

    Parameters
    ----------
    codes : array_like of int
        Raw ADC codes acquired with a constant input (shorted input, stable
        voltage reference or sensor in a thermally stable bath).
    bits : int
        Nominal resolution of the converter.
    vref : float
        Full-scale span in volts.

    Returns
    -------
    NoiseReport

    Notes
    -----
    * Effective resolution: ``bits - log2(sigma_LSB)`` (based on RMS noise).
    * Noise-free resolution: ``bits - log2(peak_to_peak_LSB)``; when the
      peak-to-peak value is 0 LSB it is reported as ``bits``.
    * When the RMS noise is below about 0.5 LSB, quantisation dominates and
      the RMS-based figures are not meaningful; a warning is added.
    """
    c = np.asarray(codes)
    if c.ndim != 1 or c.size < 2:
        raise ValueError("codes must be a 1-D array with at least 2 readings")
    if not np.issubdtype(c.dtype, np.integer):
        if not np.allclose(c, np.round(c)):
            raise ValueError("codes must be integer ADC outputs")
        c = np.round(c).astype(np.int64)
    full = 2**bits
    warnings = []
    if c.min() < 0 or c.max() > full - 1:
        raise ValueError(f"codes outside the range 0..{full - 1} for a {bits}-bit ADC")
    if c.min() == 0 or c.max() == full - 1:
        warnings.append("readings reach the ADC limits (possible clipping)")

    q = lsb(vref, bits)
    n = c.size
    cf = c.astype(float)
    mean_code = float(cf.mean())
    std_code = float(cf.std(ddof=1))
    p2p = int(c.max() - c.min())

    if std_code < 0.5:
        warnings.append(
            "RMS noise below 0.5 LSB: quantisation dominates; "
            "RMS-based resolution is not meaningful"
        )
    eff_bits = float(bits - np.log2(std_code)) if std_code > 0 else float(bits)
    eff_bits = min(eff_bits, float(bits))
    nf_bits = float(bits - np.log2(p2p)) if p2p > 0 else float(bits)

    n_eff = effective_sample_size(cf)
    if n_eff < 0.5 * n:
        warnings.append(
            f"readings are autocorrelated (n_eff = {n_eff:.0f} of {n}); "
            "u(mean) uses n_eff"
        )
    u_mean = std_code * q / np.sqrt(n_eff)

    return NoiseReport(
        n=n,
        bits=bits,
        vref=vref,
        lsb=q,
        mean_code=mean_code,
        std_code=std_code,
        peak_to_peak_code=p2p,
        mean_voltage=mean_code * q,
        rms_noise_voltage=std_code * q,
        effective_resolution_bits=eff_bits,
        noise_free_bits=nf_bits,
        n_eff=n_eff,
        u_mean_voltage=float(u_mean),
        u_quantization_voltage=quantization_uncertainty(vref, bits),
        warnings=tuple(warnings),
    )


def code_histogram(codes, bits: int):
    """Histogram of output codes and list of missing codes.

    Returns
    -------
    code_values : ndarray
        Codes from ``min(codes)`` to ``max(codes)``.
    counts : ndarray
        Occurrences of each code.
    missing : ndarray
        Codes inside the observed range that never occurred. With a slowly
        varying or noisy input covering the range, missing codes indicate
        large differential non-linearity (DNL).
    """
    c = np.asarray(codes).astype(np.int64)
    full = 2**bits
    if c.min() < 0 or c.max() > full - 1:
        raise ValueError(f"codes outside the range 0..{full - 1}")
    lo, hi = int(c.min()), int(c.max())
    counts = np.bincount(c - lo, minlength=hi - lo + 1)
    values = np.arange(lo, hi + 1)
    return values, counts, values[counts == 0]


# ---------------------------------------------------------------------------
# Dynamic test: four-parameter sine fit and ENOB
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SineFitReport:
    """Result of :func:`enob_sine`. Amplitude and residuals in volts."""

    frequency: float
    amplitude: float
    phase: float
    offset: float
    rms_residual: float
    sinad_db: float
    enob: float
    iterations: int
    converged: bool

    def summary(self) -> str:
        """Human-readable summary of the report."""
        return "\n".join([
            "ADC dynamic test (IEEE 1057 four-parameter sine fit)",
            f"  Frequency      : {self.frequency:.6g} Hz",
            f"  Amplitude      : {self.amplitude:.6g} V",
            f"  Offset         : {self.offset:.6g} V",
            f"  RMS residual   : {self.rms_residual * 1e3:.4f} mV",
            f"  SINAD          : {self.sinad_db:.2f} dB",
            f"  ENOB           : {self.enob:.2f} bits",
            f"  Converged      : {self.converged} ({self.iterations} iterations)",
        ])


def _initial_frequency(y: np.ndarray, fs: float) -> float:
    """Frequency estimate from the FFT peak with parabolic interpolation."""
    n = y.size
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft((y - y.mean()) * w))
    k = int(np.argmax(spec[1:]) + 1)
    if 1 <= k < spec.size - 1:
        a, b, c = np.log(spec[k - 1 : k + 2] + 1e-300)
        delta = 0.5 * (a - c) / (a - 2 * b + c)
    else:
        delta = 0.0
    return (k + delta) * fs / n


def enob_sine(
    signal,
    fs: float,
    bits: int,
    vref: float,
    frequency: float | None = None,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> SineFitReport:
    """Effective number of bits from a sampled sine wave.

    Fits ``A cos(2 pi f t) + B sin(2 pi f t) + C`` with the frequency as a
    fourth parameter (IEEE Std 1057, Gauss-Newton), then computes

    * ``ENOB = bits - log2(rms_residual / (LSB / sqrt(12)))`` (IEEE 1241),
    * ``SINAD = 20 log10((amplitude / sqrt(2)) / rms_residual)``.

    Parameters
    ----------
    signal : array_like
        Samples in volts (convert codes with ``codes * lsb(vref, bits)``).
    fs : float
        Sampling frequency in Hz.
    bits, vref :
        Nominal resolution and full-scale span of the converter.
    frequency : float, optional
        Initial frequency estimate in Hz. If omitted, estimated by FFT.

    Notes
    -----
    The IEEE 1241 ENOB assumes a sine close to full scale without clipping.
    Record several (ideally non-integer, co-prime) periods so that all codes
    are exercised.
    """
    y = np.asarray(signal, dtype=float)
    if y.ndim != 1 or y.size < 16:
        raise ValueError("signal must be a 1-D array with at least 16 samples")
    t = np.arange(y.size) / fs
    f = float(frequency) if frequency is not None else _initial_frequency(y, fs)

    # Three-parameter fit at the initial frequency (linear least squares)
    def three_param(freq):
        w = 2 * np.pi * freq * t
        m = np.column_stack([np.cos(w), np.sin(w), np.ones_like(t)])
        p, *_ = np.linalg.lstsq(m, y, rcond=None)
        return p

    a, b, c = three_param(f)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        w = 2 * np.pi * f * t
        cw, sw = np.cos(w), np.sin(w)
        d_f = 2 * np.pi * t * (-a * sw + b * cw)
        m = np.column_stack([cw, sw, np.ones_like(t), d_f])
        p, *_ = np.linalg.lstsq(m, y, rcond=None)
        a, b, c, df = p
        f += df
        if abs(df) <= tol * max(abs(f), 1.0):
            converged = True
            break

    w = 2 * np.pi * f * t
    resid = y - (a * np.cos(w) + b * np.sin(w) + c)
    rms_res = float(np.sqrt(np.mean(resid**2)))
    amp = float(np.hypot(a, b))
    phase = float(np.arctan2(-b, a))
    eq = quantization_uncertainty(vref, bits)
    enob = float(bits - np.log2(rms_res / eq)) if rms_res > 0 else float("inf")
    sinad = float(20 * np.log10((amp / np.sqrt(2)) / rms_res)) if rms_res > 0 else float("inf")

    return SineFitReport(
        frequency=float(f),
        amplitude=amp,
        phase=phase,
        offset=float(c),
        rms_residual=rms_res,
        sinad_db=sinad,
        enob=enob,
        iterations=it,
        converged=converged,
    )
