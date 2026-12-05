"""Spectral analysis: FFT, power spectrum, and PSD computation.

This module wraps NumPy's FFT with proper windowing, amplitude correction,
and bin-frequency mapping.  All functions return structured dataclasses so
downstream code (metrics, plotting) can access named fields without
positional confusion.

Design conventions
------------------
* **One-sided spectrum** (positive frequencies only) is returned by default
  for real input signals — consistent with standard spectrum analysers.
* **Amplitude** is normalised to peak volts (or the input unit) of a full-
  scale sinusoid, corrected for the coherent power gain of the applied window.
* **Power** is in dB relative to full-scale (dBFS) when ``full_scale`` is
  given, or in dBc (dB below the fundamental) otherwise.

Usage
-----
>>> import numpy as np
>>> from sigproc.spectral import compute_spectrum, find_peaks
>>> fs = 1e6
>>> N = 1024
>>> t  = np.arange(N) / fs
>>> x  = 0.9 * np.sin(2 * np.pi * 100e3 * t)
>>> spec = compute_spectrum(x, fs=fs, window="hann")
>>> print(f"Fundamental bin: {spec.peak_frequency:.0f} Hz")
>>> peaks = find_peaks(spec, n_peaks=5)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal as _signal

from .windows import WindowFunction, get_window

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class PowerSpectrum:
    """One-sided power spectrum of a real signal.

    Attributes:
        frequencies:    Frequency axis [Hz], length N//2 + 1.
        amplitude_db:   Amplitude spectrum [dBFS or dBc], same length.
        amplitude_linear: Amplitude spectrum [linear, same unit as input].
        power_db:       Single-sided power spectrum [dB].
        fs:             Sample rate [Hz].
        N:              Number of samples used in FFT.
        window_name:    Name of the applied window.
        df:             Frequency resolution = fs / N [Hz].
        peak_bin:       Bin index of the highest spectral peak.
        peak_frequency: Frequency of the highest spectral peak [Hz].
        peak_amplitude_db: Amplitude of the highest peak [dB].
    """

    frequencies: np.ndarray
    amplitude_db: np.ndarray
    amplitude_linear: np.ndarray
    power_db: np.ndarray
    fs: float
    N: int
    window_name: str
    df: float
    peak_bin: int
    peak_frequency: float
    peak_amplitude_db: float

    def bin_to_freq(self, bin_index: int) -> float:
        """Convert FFT bin index to frequency [Hz]."""
        return float(self.frequencies[bin_index])

    def freq_to_bin(self, freq_hz: float) -> int:
        """Return the FFT bin closest to *freq_hz*."""
        return int(np.argmin(np.abs(self.frequencies - freq_hz)))

    def __repr__(self) -> str:
        return (
            f"PowerSpectrum(N={self.N}, fs={self.fs:.3g} Hz, "
            f"df={self.df:.2f} Hz, window='{self.window_name}', "
            f"peak={self.peak_frequency:.3g} Hz @ {self.peak_amplitude_db:.1f} dB)"
        )


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def compute_spectrum(
    x: np.ndarray,
    fs: float,
    window: str = "hann",
    nfft: Optional[int] = None,
    full_scale: Optional[float] = None,
    beta: float = 8.6,
) -> PowerSpectrum:
    """Compute the one-sided amplitude and power spectrum of a real signal.

    The FFT magnitude is corrected for the coherent power gain of the window
    so that the amplitude of a full-scale sinusoid reads 0 dBFS (when
    ``full_scale`` is provided) or the true linear peak amplitude.

    Args:
        x:          Input signal (1-D real array).
        fs:         Sample rate [Hz].
        window:     Window function name. Default ``"hann"``.
        nfft:       FFT size.  Defaults to ``len(x)`` (no zero-padding).
        full_scale: Full-scale amplitude for dBFS normalisation.  If ``None``,
                    amplitudes are returned in dBc (peak = 0 dBc).
        beta:       Kaiser window beta parameter (ignored for other windows).

    Returns:
        :class:`PowerSpectrum` dataclass with all spectral quantities.

    Raises:
        ValueError: If *x* is not 1-D or *fs* <= 0.

    Example:
        >>> import numpy as np
        >>> from sigproc import compute_spectrum
        >>> fs, N = 1e6, 1024
        >>> t = np.arange(N) / fs
        >>> x = np.sin(2 * np.pi * 100e3 * t)
        >>> spec = compute_spectrum(x, fs=fs, window="blackman-harris")
        >>> print(spec)
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    N = len(x)
    nfft = nfft or N

    # Window
    win_obj: WindowFunction = get_window(window, N, beta=beta)
    x_win = win_obj.apply(x)

    # FFT — one-sided
    spectrum = np.fft.rfft(x_win, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    # Amplitude: scale by 1/N then correct for coherent gain
    # Multiply by 2 for one-sided (except DC and Nyquist)
    amp_linear = np.abs(spectrum) / (N * win_obj.coherent_gain)
    amp_linear[1:-1] *= 2.0  # one-sided correction

    # dB amplitude
    amp_lin_safe = np.where(amp_linear > 0, amp_linear, 1e-20)
    if full_scale is not None:
        amp_db = 20.0 * np.log10(amp_lin_safe / full_scale)
    else:
        peak = float(np.max(amp_lin_safe))
        amp_db = 20.0 * np.log10(amp_lin_safe / peak)  # dBc

    # Peak
    peak_bin = int(np.argmax(amp_db))
    peak_freq = float(freqs[peak_bin])
    peak_amp = float(amp_db[peak_bin])

    return PowerSpectrum(
        frequencies=freqs,
        amplitude_db=amp_db,
        amplitude_linear=amp_linear,
        power_db=amp_db.copy(),
        fs=fs,
        N=N,
        window_name=window,
        df=float(fs / nfft),
        peak_bin=peak_bin,
        peak_frequency=peak_freq,
        peak_amplitude_db=peak_amp,
    )


def compute_psd(
    x: np.ndarray,
    fs: float,
    window: str = "hann",
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Power Spectral Density using Welch's method.

    Welch's method averages multiple overlapping periodograms, trading
    frequency resolution for lower variance (smoother estimate).

    Args:
        x:        Input signal (1-D real array).
        fs:       Sample rate [Hz].
        window:   Window function name.  Default ``"hann"``.
        nperseg:  Number of samples per segment.  Defaults to ``len(x)//8``.
        noverlap: Number of overlapping samples between segments.
                  Defaults to ``nperseg // 2``.

    Returns:
        Tuple ``(frequencies, psd_db)`` where *psd_db* is in dB/Hz.

    Example:
        >>> freqs, psd = compute_psd(x, fs=1e6)
        >>> import matplotlib.pyplot as plt
        >>> plt.semilogx(freqs[1:], psd[1:])
    """
    x = np.asarray(x, dtype=float)
    nperseg = nperseg or max(64, len(x) // 8)
    noverlap = noverlap or nperseg // 2

    freqs, psd = _signal.welch(
        x,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
    )
    psd_db = 10.0 * np.log10(np.where(psd > 0, psd, 1e-30))
    return freqs, psd_db


def find_peaks(
    spec: PowerSpectrum,
    n_peaks: int = 10,
    min_height_db: float = -120.0,
    exclude_dc: bool = True,
) -> list[dict]:
    """Find the *n_peaks* largest spectral peaks in a :class:`PowerSpectrum`.

    Args:
        spec:          A computed :class:`PowerSpectrum`.
        n_peaks:       Maximum number of peaks to return.
        min_height_db: Minimum peak height threshold [dB].
        exclude_dc:    If ``True``, skip bin 0 (DC component).

    Returns:
        List of dicts, each with keys:
        ``"bin"``, ``"frequency_hz"``, ``"amplitude_db"``, ``"harmonic_order"``.
        Sorted by amplitude descending.

    Example:
        >>> peaks = find_peaks(spec, n_peaks=5)
        >>> for p in peaks:
        ...     print(f"  {p['frequency_hz']:.0f} Hz -> {p['amplitude_db']:.1f} dB")
    """
    from scipy.signal import find_peaks as _find_peaks

    amp = spec.amplitude_db.copy()
    if exclude_dc:
        amp[0] = -200.0

    peak_bins, _ = _find_peaks(amp, height=min_height_db)
    # Sort by amplitude descending
    peak_bins = sorted(peak_bins, key=lambda b: amp[b], reverse=True)
    peak_bins = peak_bins[:n_peaks]

    fundamental_freq = spec.peak_frequency if spec.peak_bin != 0 else spec.df

    results = []
    for b in peak_bins:
        freq = float(spec.frequencies[b])
        order = round(freq / fundamental_freq) if fundamental_freq > 0 else 0
        results.append(
            {
                "bin": int(b),
                "frequency_hz": freq,
                "amplitude_db": float(amp[b]),
                "harmonic_order": int(order),
            }
        )
    return results
