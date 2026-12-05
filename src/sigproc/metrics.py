"""ADC performance metrics: SNR, SFDR, SINAD, ENOB, THD.

This module implements standard ADC spectral performance metrics as defined
in **IEEE Std 1241-2010** (*IEEE Standard for Terminology and Test Methods
for Analog-to-Digital Converters*).

Metric definitions
------------------
+----------+------------------------------+------------------------------------------+
| Metric   | Full Name                    | Definition                               |
+==========+==============================+==========================================+
| SNR      | Signal-to-Noise Ratio        | Signal power / RMS noise power [dB]      |
+----------+------------------------------+------------------------------------------+
| SFDR     | Spurious-Free Dynamic Range  | Signal / worst spur [dBc]                |
+----------+------------------------------+------------------------------------------+
| SINAD    | Signal / Noise+Distortion    | Signal / (noise + harmonics) [dB]        |
+----------+------------------------------+------------------------------------------+
| THD      | Total Harmonic Distortion    | Sum of harmonic powers / signal [dB]     |
+----------+------------------------------+------------------------------------------+
| ENOB     | Effective Number of Bits     | (SINAD - 1.76) / 6.02  [bits]           |
+----------+------------------------------+------------------------------------------+

Usage
-----
>>> import numpy as np
>>> from sigproc import adc_metrics
>>> fs = 1e6
>>> N = 4096
>>> t = np.arange(N) / fs
>>> x = 0.9 * np.sin(2 * np.pi * 100e3 * t)
>>> m = adc_metrics(x, fs=fs, f_signal=100e3, n_harmonics=6)
>>> print(f"SNR   = {m.snr_db:.2f} dB")
>>> print(f"SFDR  = {m.sfdr_dbc:.2f} dBc")
>>> print(f"SINAD = {m.sinad_db:.2f} dB")
>>> print(f"ENOB  = {m.enob:.2f} bits")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .spectral import PowerSpectrum, compute_spectrum

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class ADCMetrics:
    """Container for computed ADC spectral performance metrics.

    Attributes:
        snr_db:         Signal-to-Noise Ratio [dB].
        sfdr_dbc:       Spurious-Free Dynamic Range [dBc].
        sinad_db:       Signal / (Noise + Distortion) [dB].
        thd_db:         Total Harmonic Distortion [dBc].
        enob:           Effective Number of Bits [bits].
        noise_floor_db: Average noise floor [dBc].
        signal_bin:     FFT bin index of the fundamental.
        signal_freq_hz: Frequency of the fundamental [Hz].
        harmonics:      List of dicts with harmonic info (order, freq, amplitude).
        worst_spur_db:  Amplitude of the worst spurious tone [dBc].
        worst_spur_hz:  Frequency of the worst spur [Hz].
        n_harmonics:    Number of harmonics included in THD.
        window_used:    Name of the window applied before FFT.
    """

    snr_db: float
    sfdr_dbc: float
    sinad_db: float
    thd_db: float
    enob: float
    noise_floor_db: float
    signal_bin: int
    signal_freq_hz: float
    harmonics: list[dict] = field(default_factory=list)
    worst_spur_db: float = 0.0
    worst_spur_hz: float = 0.0
    n_harmonics: int = 6
    window_used: str = "hann"

    def summary(self) -> str:
        """Return a formatted multi-line summary of all metrics."""
        lines = [
            "=" * 46,
            "  ADC Spectral Performance Metrics",
            "=" * 46,
            (
                f"  Signal           : {self.signal_freq_hz / 1e3:>8.3f} kHz  "
                f"(bin {self.signal_bin})"
            ),
            f"  Window           : {self.window_used}",
            f"  Harmonics in THD : {self.n_harmonics}",
            "-" * 46,
            f"  SNR              : {self.snr_db:>8.2f} dB",
            f"  SFDR             : {self.sfdr_dbc:>8.2f} dBc",
            f"  SINAD            : {self.sinad_db:>8.2f} dB",
            f"  THD              : {self.thd_db:>8.2f} dBc",
            f"  ENOB             : {self.enob:>8.2f} bits",
            f"  Noise floor      : {self.noise_floor_db:>8.2f} dBc",
            "-" * 46,
            (
                f"  Worst spur       : {self.worst_spur_db:>8.2f} dBc  "
                f"@ {self.worst_spur_hz / 1e3:.3f} kHz"
            ),
        ]
        if self.harmonics:
            lines.append("  Harmonics:")
            for h in self.harmonics:
                lines.append(
                    f"    H{h['order']:2d}: {h['frequency_hz'] / 1e3:8.3f} kHz  "
                    f"{h['amplitude_db']:>8.2f} dBc"
                )
        lines.append("=" * 46)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"ADCMetrics(SNR={self.snr_db:.2f} dB, SFDR={self.sfdr_dbc:.2f} dBc, "
            f"SINAD={self.sinad_db:.2f} dB, ENOB={self.enob:.2f} bits)"
        )


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------


def compute_snr(
    x: np.ndarray,
    fs: float,
    f_signal: float,
    window: str = "hann",
    signal_bins_guard: int = 3,
    exclude_dc_bins: int = 2,
) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in dB.

    SNR is defined as the ratio of the RMS signal power to the RMS noise
    power, where noise excludes DC, the fundamental, and its harmonics.

    Args:
        x:                  Input signal (1-D array of ADC codes or voltages).
        fs:                 Sample rate [Hz].
        f_signal:           Fundamental signal frequency [Hz].
        window:             Window function name.  Default ``"hann"``.
        signal_bins_guard:  Number of bins on each side of the fundamental
                            to exclude from the noise floor estimate.
        exclude_dc_bins:    Number of DC bins to exclude.

    Returns:
        SNR in dB.

    Example:
        >>> snr = compute_snr(x, fs=1e6, f_signal=100e3)
        >>> print(f"SNR = {snr:.2f} dB")
    """
    spec = compute_spectrum(x, fs=fs, window=window)
    return _snr_from_spectrum(spec, f_signal, signal_bins_guard, exclude_dc_bins)


def compute_sfdr(
    x: np.ndarray,
    fs: float,
    f_signal: float,
    window: str = "hann",
    signal_bins_guard: int = 3,
) -> float:
    """Compute Spurious-Free Dynamic Range (SFDR) in dBc.

    SFDR is the ratio of the fundamental amplitude to the largest spurious
    tone (harmonic or non-harmonic) in the spectrum.

    Args:
        x:                  Input signal.
        fs:                 Sample rate [Hz].
        f_signal:           Fundamental signal frequency [Hz].
        window:             Window function name.  Default ``"hann"``.
        signal_bins_guard:  Guard bins around the fundamental.

    Returns:
        SFDR in dBc (positive value = fundamental is larger than worst spur).

    Example:
        >>> sfdr = compute_sfdr(x, fs=1e6, f_signal=100e3)
        >>> print(f"SFDR = {sfdr:.2f} dBc")
    """
    spec = compute_spectrum(x, fs=fs, window=window)
    signal_bin = spec.freq_to_bin(f_signal)
    amp = spec.amplitude_db.copy()
    # Blank the signal
    lo = max(0, signal_bin - signal_bins_guard)
    hi = min(len(amp), signal_bin + signal_bins_guard + 1)
    amp[lo:hi] = -200.0
    amp[0] = -200.0  # exclude DC
    worst_spur_db = float(np.max(amp))
    return float(spec.amplitude_db[signal_bin] - worst_spur_db)


def compute_thd(
    x: np.ndarray,
    fs: float,
    f_signal: float,
    n_harmonics: int = 6,
    window: str = "hann",
) -> float:
    """Compute Total Harmonic Distortion (THD) in dBc.

    THD is the ratio of the RMS sum of harmonic powers (H2 … H_{n}) to the
    fundamental power.

    Args:
        x:           Input signal.
        fs:          Sample rate [Hz].
        f_signal:    Fundamental frequency [Hz].
        n_harmonics: Number of harmonics to include (H2 … H_n).
        window:      Window function name.  Default ``"hann"``.

    Returns:
        THD in dBc (negative value indicates harmonics are below fundamental).

    Example:
        >>> thd = compute_thd(x, fs=1e6, f_signal=100e3, n_harmonics=5)
        >>> print(f"THD = {thd:.2f} dBc")
    """
    spec = compute_spectrum(x, fs=fs, window=window)
    return _thd_from_spectrum(spec, f_signal, n_harmonics)


def compute_enob(
    x: np.ndarray,
    fs: float,
    f_signal: float,
    window: str = "hann",
    n_harmonics: int = 6,
) -> float:
    """Compute Effective Number of Bits (ENOB).

    ENOB is derived from SINAD using the formula:

        ENOB = (SINAD_dB - 1.76) / 6.02

    This represents the number of bits of an ideal ADC that would have the
    same SINAD as the device under test.

    Args:
        x:           Input signal.
        fs:          Sample rate [Hz].
        f_signal:    Fundamental frequency [Hz].
        window:      Window function name.  Default ``"hann"``.
        n_harmonics: Number of harmonics for SINAD calculation.

    Returns:
        ENOB in bits.

    Example:
        >>> enob = compute_enob(x, fs=1e6, f_signal=100e3)
        >>> print(f"ENOB = {enob:.2f} bits")
    """
    m = adc_metrics(x, fs=fs, f_signal=f_signal, window=window, n_harmonics=n_harmonics)
    return m.enob


# ---------------------------------------------------------------------------
# Combined metric computation
# ---------------------------------------------------------------------------


def adc_metrics(
    x: np.ndarray,
    fs: float,
    f_signal: float,
    window: str = "hann",
    n_harmonics: int = 6,
    signal_bins_guard: int = 3,
    exclude_dc_bins: int = 2,
    full_scale: Optional[float] = None,
) -> ADCMetrics:
    """Compute all ADC spectral performance metrics in one pass.

    This is the **recommended entry point** for ADC analysis.  It computes the
    FFT once and derives SNR, SFDR, SINAD, THD, ENOB, and harmonic table from
    the same spectrum.

    Args:
        x:                  ADC output samples (codes or voltage).
        fs:                 Sample rate [Hz].
        f_signal:           Input signal frequency [Hz].
        window:             FFT window.  Default ``"hann"``.
        n_harmonics:        Number of harmonics H2 … H_n for THD/SINAD.
        signal_bins_guard:  Guard bands around signal/harmonic bins [bins].
        exclude_dc_bins:    Number of DC bins to exclude from noise floor.
        full_scale:         Full-scale value for dBFS normalisation. Optional.

    Returns:
        :class:`ADCMetrics` dataclass with all metrics and harmonic table.

    Raises:
        ValueError: If *f_signal* >= fs/2 or *x* is not 1-D.

    Example:
        >>> m = adc_metrics(x, fs=1e6, f_signal=100e3, n_harmonics=6)
        >>> print(m.summary())
        >>> print(f"ENOB = {m.enob:.2f} bits")
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    if f_signal >= fs / 2:
        raise ValueError(
            f"f_signal ({f_signal} Hz) must be below Nyquist ({fs / 2} Hz)."
        )

    spec = compute_spectrum(x, fs=fs, window=window, full_scale=full_scale)
    signal_bin = spec.freq_to_bin(f_signal)
    signal_amp_db = float(spec.amplitude_db[signal_bin])

    amp = spec.amplitude_db  # shape (N//2+1,)
    N_bins = len(amp)

    # Integrate signal power across the window main lobe (IEEE Std 1241)
    sig_lo = max(0, signal_bin - signal_bins_guard)
    sig_hi = min(N_bins, signal_bin + signal_bins_guard + 1)
    signal_power = float(np.sum(10.0 ** (amp[sig_lo:sig_hi] / 10.0)))

    # --- Harmonic bins ---
    harmonic_info: list[dict] = []
    harmonic_bins: set[int] = set()

    for order in range(2, n_harmonics + 2):
        h_freq = order * f_signal
        if h_freq >= fs / 2:
            break
        h_bin = spec.freq_to_bin(h_freq)
        harmonic_bins.update(
            range(
                max(0, h_bin - signal_bins_guard),
                min(N_bins, h_bin + signal_bins_guard + 1),
            )
        )
        harmonic_info.append(
            {
                "order": order,
                "frequency_hz": float(spec.frequencies[h_bin]),
                "amplitude_db": float(amp[h_bin]),
            }
        )

    # Blank sets
    signal_bins_set = set(
        range(
            max(0, signal_bin - signal_bins_guard),
            min(N_bins, signal_bin + signal_bins_guard + 1),
        )
    )
    dc_bins_set = set(range(min(exclude_dc_bins + 1, N_bins)))
    excluded_bins = signal_bins_set | harmonic_bins | dc_bins_set

    # --- Noise floor (noise only, exclude signal + harmonics + DC) ---
    noise_mask = np.ones(N_bins, dtype=bool)
    for b in excluded_bins:
        if b < N_bins:
            noise_mask[b] = False
    noise_power = float(np.sum(10.0 ** (amp[noise_mask] / 10.0)))
    noise_floor_db = float(np.mean(amp[noise_mask]))

    # --- SNR ---
    snr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-30))

    # --- THD ---
    harmonic_power = sum(10.0 ** (h["amplitude_db"] / 10.0) for h in harmonic_info)
    if harmonic_power > 0:
        thd_db = 10.0 * math.log10(harmonic_power / signal_power)
    else:
        thd_db = -120.0

    # --- SINAD ---
    sinad_denominator = noise_power + harmonic_power
    if sinad_denominator > 0:
        sinad_db = 10.0 * math.log10(signal_power / sinad_denominator)
    else:
        sinad_db = 120.0

    # --- ENOB ---
    enob = (sinad_db - 1.76) / 6.02

    # --- SFDR (worst spur = max of everything except signal and DC) ---
    spur_mask = np.ones(N_bins, dtype=bool)
    for b in signal_bins_set | dc_bins_set:
        if b < N_bins:
            spur_mask[b] = False
    worst_spur_bin = int(np.argmax(np.where(spur_mask, amp, -200.0)))
    worst_spur_db = float(amp[worst_spur_bin])
    worst_spur_hz = float(spec.frequencies[worst_spur_bin])
    sfdr_dbc = float(signal_amp_db - worst_spur_db)

    return ADCMetrics(
        snr_db=snr_db,
        sfdr_dbc=sfdr_dbc,
        sinad_db=sinad_db,
        thd_db=thd_db,
        enob=enob,
        noise_floor_db=noise_floor_db,
        signal_bin=signal_bin,
        signal_freq_hz=float(spec.frequencies[signal_bin]),
        harmonics=harmonic_info,
        worst_spur_db=worst_spur_db,
        worst_spur_hz=worst_spur_hz,
        n_harmonics=n_harmonics,
        window_used=window,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _snr_from_spectrum(
    spec: PowerSpectrum,
    f_signal: float,
    signal_bins_guard: int = 3,
    exclude_dc_bins: int = 2,
) -> float:
    """Compute SNR directly from a pre-computed spectrum."""
    signal_bin = spec.freq_to_bin(f_signal)
    N_bins = len(spec.amplitude_db)
    sig_lo = max(0, signal_bin - signal_bins_guard)
    sig_hi = min(N_bins, signal_bin + signal_bins_guard + 1)
    signal_power = float(np.sum(10.0 ** (spec.amplitude_db[sig_lo:sig_hi] / 10.0)))

    excluded = set(range(sig_lo, sig_hi))
    excluded |= set(range(min(exclude_dc_bins + 1, N_bins)))
    noise_mask = np.ones(N_bins, dtype=bool)
    for b in excluded:
        noise_mask[b] = False
    noise_power = float(np.sum(10.0 ** (spec.amplitude_db[noise_mask] / 10.0)))
    return 10.0 * math.log10(signal_power / max(noise_power, 1e-30))


def _thd_from_spectrum(
    spec: PowerSpectrum,
    f_signal: float,
    n_harmonics: int = 6,
) -> float:
    """Compute THD directly from a pre-computed spectrum."""
    signal_bin = spec.freq_to_bin(f_signal)
    signal_power = 10.0 ** (spec.amplitude_db[signal_bin] / 10.0)
    harmonic_power = 0.0
    for order in range(2, n_harmonics + 2):
        h_freq = order * f_signal
        if h_freq >= spec.fs / 2:
            break
        h_bin = spec.freq_to_bin(h_freq)
        harmonic_power += 10.0 ** (spec.amplitude_db[h_bin] / 10.0)
    if harmonic_power <= 0 or signal_power <= 0:
        return -120.0
    return 10.0 * math.log10(harmonic_power / signal_power)
