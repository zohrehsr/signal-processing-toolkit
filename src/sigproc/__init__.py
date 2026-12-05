"""Signal Processing Toolkit — Public API.

A Python toolkit for digital signal processing with a focus on ADC
spectral analysis and performance metrics (IEEE Std 1241 compliant).

Modules
-------
windows  : Window functions with spectral leakage and gain metrics
spectral : FFT, power spectrum, PSD, coherent averaging
metrics  : SNR, SFDR, SINAD, ENOB, THD, harmonic analysis
plotting : Publication-quality spectrum and window visualizations

Typical usage
-------------
>>> import numpy as np
>>> from sigproc import compute_spectrum, adc_metrics
>>> fs = 1e6                              # 1 MHz sample rate
>>> t = np.arange(1024) / fs
>>> x = np.sin(2 * np.pi * 100e3 * t)   # 100 kHz sine
>>> spec = compute_spectrum(x, fs=fs, window="hann")
>>> metrics = adc_metrics(x, fs=fs, f_signal=100e3)
>>> print(f"SNR = {metrics.snr_db:.2f} dB")
>>> print(f"ENOB = {metrics.enob:.2f} bits")
"""

__version__ = "0.1.0"

from .metrics import (
    ADCMetrics,
    adc_metrics,
    compute_enob,
    compute_sfdr,
    compute_snr,
    compute_thd,
)
from .spectral import PowerSpectrum, compute_psd, compute_spectrum, find_peaks
from .windows import WindowFunction, get_window, list_windows

__all__ = [
    "__version__",
    # Windows
    "WindowFunction",
    "get_window",
    "list_windows",
    # Spectral
    "PowerSpectrum",
    "compute_spectrum",
    "compute_psd",
    "find_peaks",
    # Metrics
    "ADCMetrics",
    "adc_metrics",
    "compute_snr",
    "compute_sfdr",
    "compute_thd",
    "compute_enob",
]
