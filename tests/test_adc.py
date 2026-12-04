import numpy as np
import pytest

from pymetrology import (
    characterize_noise,
    code_histogram,
    effective_sample_size,
    enob_sine,
    lsb,
    quantization_uncertainty,
)


def ideal_adc(v, bits, vref):
    """Ideal mid-tread quantiser with clipping."""
    q = vref / 2**bits
    return np.clip(np.round(v / q), 0, 2**bits - 1).astype(np.int64)


def test_lsb_and_quantization():
    assert lsb(3.3, 12) == pytest.approx(3.3 / 4096)
    assert quantization_uncertainty(3.3, 12) == pytest.approx(3.3 / 4096 / np.sqrt(12))
    with pytest.raises(ValueError):
        lsb(3.3, 0)


def test_noise_recovers_known_sigma():
    rng = np.random.default_rng(1)
    bits, vref = 12, 3.3
    q = lsb(vref, bits)
    sigma_lsb = 3.0
    v = 1.65 + rng.normal(0, sigma_lsb * q, 20000)
    rep = characterize_noise(ideal_adc(v, bits, vref), bits, vref)
    expected = np.sqrt(sigma_lsb**2 + 1 / 12)  # Gaussian + quantisation
    assert rep.std_code == pytest.approx(expected, rel=0.03)
    assert rep.effective_resolution_bits == pytest.approx(bits - np.log2(expected), abs=0.05)
    assert rep.n_eff == pytest.approx(rep.n, rel=0.05)
    assert not rep.warnings


def test_noise_warns_on_autocorrelation():
    rng = np.random.default_rng(2)
    e = rng.normal(0, 5, 5000)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, e.size):
        x[i] = 0.95 * x[i - 1] + e[i]
    codes = np.round(2000 + x).astype(int)
    rep = characterize_noise(codes, 12, 3.3)
    assert rep.n_eff < 0.1 * rep.n
    assert any("autocorrelated" in w for w in rep.warnings)


def test_noise_rejects_out_of_range():
    with pytest.raises(ValueError):
        characterize_noise([0, 5000], 12, 3.3)


def test_effective_sample_size_white():
    rng = np.random.default_rng(3)
    assert effective_sample_size(rng.normal(size=10000)) == pytest.approx(10000, rel=0.05)


def test_code_histogram_missing_codes():
    values, counts, missing = code_histogram([10, 10, 11, 13, 13], 12)
    assert list(values) == [10, 11, 12, 13]
    assert list(counts) == [2, 1, 0, 2]
    assert list(missing) == [12]


@pytest.mark.parametrize("bits", [10, 12, 14])
def test_enob_ideal_adc_close_to_nominal(bits):
    vref, fs, f0, n = 3.3, 10_000.0, 97.3, 20000
    t = np.arange(n) / fs
    amp = 0.49 * vref
    v = vref / 2 + amp * np.sin(2 * np.pi * f0 * t + 0.3)
    signal = ideal_adc(v, bits, vref) * lsb(vref, bits)
    rep = enob_sine(signal, fs, bits, vref)
    assert rep.converged
    assert rep.frequency == pytest.approx(f0, rel=1e-6)
    assert rep.amplitude == pytest.approx(amp, rel=1e-3)
    assert rep.enob == pytest.approx(bits, abs=0.1)


def test_enob_drops_with_noise():
    rng = np.random.default_rng(4)
    bits, vref, fs, f0, n = 12, 3.3, 10_000.0, 51.7, 20000
    q = lsb(vref, bits)
    t = np.arange(n) / fs
    v = vref / 2 + 0.49 * vref * np.sin(2 * np.pi * f0 * t)
    v += rng.normal(0, 4 * q, n)
    rep = enob_sine(ideal_adc(v, bits, vref) * q, fs, bits, vref)
    expected = bits - np.log2(np.sqrt(16 + 1 / 12) / np.sqrt(1 / 12))
    assert rep.enob == pytest.approx(expected, abs=0.1)
