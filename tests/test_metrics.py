"""Unit tests for sigproc.metrics module."""

import numpy as np
import pytest

from sigproc.metrics import (
    ADCMetrics,
    adc_metrics,
    compute_enob,
    compute_sfdr,
    compute_snr,
    compute_thd,
)

# ---------------------------------------------------------------------------
# Signal generators
# ---------------------------------------------------------------------------


def _ideal_sine(
    fs: float = 1e6, f: float = 100e3, N: int = 4096, amplitude: float = 0.9
) -> np.ndarray:
    t = np.arange(N) / fs
    return amplitude * np.sin(2 * np.pi * f * t)


def _noisy_sine(
    fs: float = 1e6,
    f: float = 100e3,
    N: int = 4096,
    amplitude: float = 0.9,
    noise_std: float = 0.01,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(N) / fs
    signal = amplitude * np.sin(2 * np.pi * f * t)
    return signal + rng.normal(0, noise_std, N)


def _distorted_sine(
    fs: float = 1e6, f: float = 100e3, N: int = 4096, thd_ratio: float = 0.05
) -> np.ndarray:
    """Generate a sine with controlled harmonic distortion."""
    t = np.arange(N) / fs
    signal = np.sin(2 * np.pi * f * t)
    signal += thd_ratio * np.sin(2 * np.pi * 2 * f * t)  # H2
    signal += thd_ratio * np.sin(2 * np.pi * 3 * f * t)  # H3
    return signal


# ---------------------------------------------------------------------------
# SNR tests
# ---------------------------------------------------------------------------


class TestComputeSNR:
    def test_high_snr_for_clean_signal(self):
        x = _ideal_sine()
        snr = compute_snr(
            x, fs=1e6, f_signal=100e3, window="blackman-harris", signal_bins_guard=4
        )
        # Noiseless sine with IEEE 1241 Blackman-Harris window: SNR should be very high
        assert snr > 60.0

    def test_snr_decreases_with_noise(self):
        clean = _ideal_sine()
        noisy = _noisy_sine(noise_std=0.05)
        snr_clean = compute_snr(clean, fs=1e6, f_signal=100e3)
        snr_noisy = compute_snr(noisy, fs=1e6, f_signal=100e3)
        assert snr_clean > snr_noisy

    def test_snr_is_positive_for_valid_signal(self):
        x = _noisy_sine()
        snr = compute_snr(x, fs=1e6, f_signal=100e3)
        assert snr > 0.0

    @pytest.mark.parametrize("window", ["hann", "blackman-harris", "flat-top"])
    def test_snr_different_windows(self, window):
        x = _noisy_sine()
        snr = compute_snr(x, fs=1e6, f_signal=100e3, window=window)
        assert np.isfinite(snr)
        assert snr > 20.0


# ---------------------------------------------------------------------------
# SFDR tests
# ---------------------------------------------------------------------------


class TestComputeSFDR:
    def test_sfdr_positive(self):
        x = _noisy_sine()
        sfdr = compute_sfdr(x, fs=1e6, f_signal=100e3)
        assert sfdr > 0.0

    def test_sfdr_decreases_with_harmonics(self):
        clean = _ideal_sine()
        distorted = _distorted_sine(thd_ratio=0.1)
        sfdr_clean = compute_sfdr(clean, fs=1e6, f_signal=100e3)
        sfdr_distorted = compute_sfdr(distorted, fs=1e6, f_signal=100e3)
        assert sfdr_clean > sfdr_distorted

    def test_sfdr_is_finite(self):
        x = _noisy_sine()
        sfdr = compute_sfdr(x, fs=1e6, f_signal=100e3)
        assert np.isfinite(sfdr)


# ---------------------------------------------------------------------------
# THD tests
# ---------------------------------------------------------------------------


class TestComputeTHD:
    def test_thd_negative_dbc(self):
        """THD in dBc should be negative (harmonics < fundamental)."""
        x = _distorted_sine()
        thd = compute_thd(x, fs=1e6, f_signal=100e3, n_harmonics=4)
        assert thd < 0.0

    def test_thd_increases_with_distortion(self):
        low_dist = _distorted_sine(thd_ratio=0.01)
        high_dist = _distorted_sine(thd_ratio=0.10)
        thd_low = compute_thd(low_dist, fs=1e6, f_signal=100e3)
        thd_high = compute_thd(high_dist, fs=1e6, f_signal=100e3)
        assert thd_high > thd_low  # less negative = more distortion

    def test_thd_clean_sine_very_negative(self):
        x = _ideal_sine()
        thd = compute_thd(x, fs=1e6, f_signal=100e3, n_harmonics=5)
        assert thd < -40.0  # should be very low for clean signal

    @pytest.mark.parametrize("n_harm", [2, 4, 6, 8])
    def test_thd_harmonic_count(self, n_harm):
        x = _distorted_sine()
        thd = compute_thd(x, fs=1e6, f_signal=100e3, n_harmonics=n_harm)
        assert np.isfinite(thd)


# ---------------------------------------------------------------------------
# ENOB tests
# ---------------------------------------------------------------------------


class TestComputeENOB:
    def test_enob_reasonable_range(self):
        x = _noisy_sine(noise_std=0.001)
        enob = compute_enob(x, fs=1e6, f_signal=100e3, window="blackman-harris")
        # Reasonable ENOB for a 10+ bit ADC with low additive noise
        assert 8.0 < enob < 20.0

    def test_enob_decreases_with_noise(self):
        low_noise = _noisy_sine(noise_std=0.001)
        high_noise = _noisy_sine(noise_std=0.05)
        enob_low = compute_enob(low_noise, fs=1e6, f_signal=100e3)
        enob_high = compute_enob(high_noise, fs=1e6, f_signal=100e3)
        assert enob_low > enob_high

    def test_enob_formula(self):
        """ENOB = (SINAD - 1.76) / 6.02."""
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        expected = (m.sinad_db - 1.76) / 6.02
        assert m.enob == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Combined adc_metrics tests
# ---------------------------------------------------------------------------


class TestADCMetrics:
    def test_returns_adc_metrics_object(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        assert isinstance(m, ADCMetrics)

    def test_signal_frequency_close_to_input(self):
        fs = 1e6
        f_sig = 100e3
        x = _noisy_sine(fs=fs, f=f_sig, N=4096)
        m = adc_metrics(x, fs=fs, f_signal=f_sig)
        # Signal frequency should be within ±2 bins
        df = fs / 4096
        assert abs(m.signal_freq_hz - f_sig) <= 2 * df

    def test_harmonics_list_populated(self):
        x = _distorted_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3, n_harmonics=4)
        assert len(m.harmonics) > 0

    def test_harmonic_dicts_have_required_keys(self):
        x = _distorted_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        for h in m.harmonics:
            assert "order" in h
            assert "frequency_hz" in h
            assert "amplitude_db" in h

    def test_invalid_1d_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            adc_metrics(np.ones((4, 4)), fs=1e6, f_signal=100e3)

    def test_f_above_nyquist_raises(self):
        with pytest.raises(ValueError, match="Nyquist"):
            adc_metrics(np.ones(1024), fs=1e6, f_signal=600e3)

    def test_sfdr_positive(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        assert m.sfdr_dbc > 0.0

    def test_all_metrics_finite(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        for attr in ("snr_db", "sfdr_dbc", "sinad_db", "thd_db", "enob"):
            assert np.isfinite(getattr(m, attr)), f"{attr} is not finite"

    def test_summary_contains_key_metrics(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3)
        summary = m.summary()
        for keyword in ("SNR", "SFDR", "SINAD", "THD", "ENOB"):
            assert keyword in summary

    def test_window_name_stored(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3, window="blackman-harris")
        assert m.window_used == "blackman-harris"

    def test_n_harmonics_stored(self):
        x = _noisy_sine()
        m = adc_metrics(x, fs=1e6, f_signal=100e3, n_harmonics=4)
        assert m.n_harmonics == 4
