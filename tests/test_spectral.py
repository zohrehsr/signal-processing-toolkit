"""Unit tests for sigproc.spectral module."""

import numpy as np
import pytest

from sigproc.spectral import PowerSpectrum, compute_psd, compute_spectrum, find_peaks


def _pure_sine(
    fs: float = 1e6, f: float = 100e3, N: int = 1024, amplitude: float = 1.0
) -> np.ndarray:
    """Generate a noiseless sine wave."""
    t = np.arange(N) / fs
    return amplitude * np.sin(2 * np.pi * f * t)


class TestComputeSpectrum:
    def test_returns_power_spectrum(self):
        x = _pure_sine()
        spec = compute_spectrum(x, fs=1e6)
        assert isinstance(spec, PowerSpectrum)

    def test_frequency_axis_length(self):
        N = 1024
        x = _pure_sine(N=N)
        spec = compute_spectrum(x, fs=1e6)
        assert len(spec.frequencies) == N // 2 + 1

    def test_df_correct(self):
        N = 1024
        fs = 1e6
        x = _pure_sine(N=N, fs=fs)
        spec = compute_spectrum(x, fs=fs)
        assert spec.df == pytest.approx(fs / N, rel=1e-6)

    def test_peak_at_correct_frequency(self):
        fs = 1e6
        f_signal = 100e3
        x = _pure_sine(fs=fs, f=f_signal, N=4096)
        spec = compute_spectrum(x, fs=fs, window="hann")
        # Allow ±2 bins tolerance due to windowing
        assert abs(spec.peak_frequency - f_signal) <= 2 * spec.df

    def test_1d_input_required(self):
        with pytest.raises(ValueError, match="1-D"):
            compute_spectrum(np.ones((10, 10)), fs=1e6)

    def test_positive_fs_required(self):
        with pytest.raises(ValueError, match="positive"):
            compute_spectrum(np.ones(64), fs=-1e6)

    @pytest.mark.parametrize(
        "window", ["rectangular", "hann", "hamming", "blackman-harris"]
    )
    def test_all_windows_produce_valid_spectrum(self, window):
        x = _pure_sine(N=512)
        spec = compute_spectrum(x, fs=1e6, window=window)
        assert np.all(np.isfinite(spec.amplitude_db))
        assert spec.peak_amplitude_db == pytest.approx(0.0, abs=1.0)

    def test_full_scale_normalisation(self):
        fs = 1e6
        amp = 0.9
        x = _pure_sine(fs=fs, f=100e3, N=4096, amplitude=amp)
        spec = compute_spectrum(x, fs=fs, window="hann", full_scale=1.0)
        expected_db = 20 * np.log10(amp)  # approximately
        assert spec.peak_amplitude_db == pytest.approx(expected_db, abs=2.0)

    def test_nfft_zero_padding(self):
        N = 512
        x = _pure_sine(N=N)
        spec = compute_spectrum(x, fs=1e6, nfft=2 * N)
        # With zero-padding, the frequency axis is longer
        assert len(spec.frequencies) == N + 1  # nfft//2 + 1

    def test_amplitude_linear_non_negative(self):
        x = _pure_sine()
        spec = compute_spectrum(x, fs=1e6)
        assert np.all(spec.amplitude_linear >= 0)

    def test_bin_to_freq_and_back(self):
        x = _pure_sine()
        spec = compute_spectrum(x, fs=1e6)
        f = spec.bin_to_freq(10)
        b = spec.freq_to_bin(f)
        assert b == 10


class TestComputePSD:
    def test_returns_tuple_of_arrays(self):
        x = _pure_sine(N=4096)
        freqs, psd = compute_psd(x, fs=1e6)
        assert isinstance(freqs, np.ndarray)
        assert isinstance(psd, np.ndarray)
        assert len(freqs) == len(psd)

    def test_freqs_start_at_zero(self):
        x = _pure_sine(N=4096)
        freqs, _ = compute_psd(x, fs=1e6)
        assert freqs[0] == 0.0

    def test_freqs_end_at_nyquist(self):
        fs = 1e6
        x = _pure_sine(N=4096, fs=fs)
        freqs, _ = compute_psd(x, fs=fs)
        assert freqs[-1] == pytest.approx(fs / 2, rel=0.01)

    def test_psd_values_are_finite(self):
        x = _pure_sine(N=4096) + np.random.default_rng(0).normal(0, 0.01, 4096)
        _, psd = compute_psd(x, fs=1e6)
        assert np.all(np.isfinite(psd))


class TestFindPeaks:
    def test_find_fundamental(self):
        fs = 1e6
        f_signal = 100e3
        x = _pure_sine(fs=fs, f=f_signal, N=4096)
        spec = compute_spectrum(x, fs=fs, window="hann")
        peaks = find_peaks(spec, n_peaks=1)
        assert len(peaks) == 1
        assert abs(peaks[0]["frequency_hz"] - f_signal) <= 2 * spec.df

    def test_peak_dict_has_required_keys(self):
        x = _pure_sine(N=1024)
        spec = compute_spectrum(x, fs=1e6)
        peaks = find_peaks(spec, n_peaks=3)
        for p in peaks:
            assert "bin" in p
            assert "frequency_hz" in p
            assert "amplitude_db" in p
            assert "harmonic_order" in p

    def test_peaks_sorted_by_amplitude_descending(self):
        x = _pure_sine()
        spec = compute_spectrum(x, fs=1e6)
        peaks = find_peaks(spec, n_peaks=5)
        amps = [p["amplitude_db"] for p in peaks]
        assert amps == sorted(amps, reverse=True)

    def test_exclude_dc_removes_bin_zero(self):
        x = _pure_sine() + 0.5  # add DC offset
        spec = compute_spectrum(x, fs=1e6)
        peaks = find_peaks(spec, n_peaks=10, exclude_dc=True)
        for p in peaks:
            assert p["bin"] != 0

    def test_max_peaks_respected(self):
        x = _pure_sine(N=2048)
        spec = compute_spectrum(x, fs=1e6)
        peaks = find_peaks(spec, n_peaks=3)
        assert len(peaks) <= 3
