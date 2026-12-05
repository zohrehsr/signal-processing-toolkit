"""Publication-quality spectrum and ADC analysis plots.

All public functions return a ``matplotlib.figure.Figure`` so callers can
save, embed, or further customise the output.

Usage
-----
>>> from sigproc import compute_spectrum, adc_metrics
>>> from sigproc.plotting import (
...     plot_spectrum,
...     plot_window_comparison,
...     plot_adc_metrics,
...     plot_snr_vs_frequency,
... )
>>> spec = compute_spectrum(x, fs=1e6, window="blackman-harris")
>>> fig = plot_spectrum(spec)
>>> fig.savefig("spectrum.png", dpi=150)
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .metrics import ADCMetrics
from .spectral import PowerSpectrum
from .windows import compare_windows

# ---------------------------------------------------------------------------
# Colour palette (accessible)
# ---------------------------------------------------------------------------
_BLUE = "#1f77b4"
_ORANGE = "#ff7f0e"
_GREEN = "#2ca02c"
_RED = "#d62728"
_PURPLE = "#9467bd"
_GREY = "#7f7f7f"
_DARK = "#333333"

_WINDOW_COLORS = [_BLUE, _ORANGE, _GREEN, _RED, _PURPLE, _GREY, "#8c564b", "#e377c2"]


# ---------------------------------------------------------------------------
# 1. Spectrum plot
# ---------------------------------------------------------------------------


def plot_spectrum(
    spec: PowerSpectrum,
    title: Optional[str] = None,
    highlight_harmonics: Optional[float] = None,
    n_harmonics: int = 6,
    db_floor: float = -120.0,
    figsize: tuple[float, float] = (10, 5),
) -> plt.Figure:
    """Plot a one-sided amplitude spectrum.

    Args:
        spec:                :class:`~sigproc.spectral.PowerSpectrum` to plot.
        title:               Plot title.  Defaults to auto-generated.
        highlight_harmonics: If a frequency [Hz] is given, overlay vertical
                             dashed lines at H2 … H_n for that fundamental.
        n_harmonics:         Number of harmonics to mark (if *highlight_harmonics*
                             is set).
        db_floor:            Y-axis lower limit [dB].
        figsize:             Figure size (width, height) in inches.

    Returns:
        ``matplotlib.figure.Figure``

    Example:
        >>> fig = plot_spectrum(spec, highlight_harmonics=100e3, n_harmonics=5)
        >>> fig.savefig("spectrum.png", dpi=150)
    """
    fig, ax = plt.subplots(figsize=figsize)

    freqs_khz = spec.frequencies / 1e3
    ax.plot(freqs_khz, spec.amplitude_db, color=_BLUE, linewidth=0.8, label="Spectrum")

    # Peak marker
    ax.axvline(
        spec.peak_frequency / 1e3,
        color=_RED,
        linestyle="--",
        linewidth=0.8,
        label=f"Peak: {spec.peak_frequency / 1e3:.3f} kHz",
    )
    ax.annotate(
        f"{spec.peak_amplitude_db:.1f} dB",
        xy=(spec.peak_frequency / 1e3, spec.peak_amplitude_db),
        xytext=(10, -15),
        textcoords="offset points",
        fontsize=8,
        color=_RED,
    )

    # Harmonic markers
    if highlight_harmonics is not None:
        for order in range(2, n_harmonics + 2):
            h_freq = order * highlight_harmonics
            if h_freq >= spec.fs / 2:
                break
            h_bin = spec.freq_to_bin(h_freq)
            ax.axvline(
                spec.frequencies[h_bin] / 1e3,
                color=_ORANGE,
                linestyle=":",
                linewidth=0.7,
                alpha=0.8,
            )
            ax.text(
                spec.frequencies[h_bin] / 1e3,
                db_floor + 5,
                f"H{order}",
                fontsize=7,
                color=_ORANGE,
                ha="center",
            )

    ax.set_xlabel("Frequency [kHz]", fontsize=11)
    ax.set_ylabel("Amplitude [dBc]", fontsize=11)
    ax.set_ylim(db_floor, 5)
    ax.set_xlim(0, spec.fs / 2 / 1e3)
    ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=9)

    _title = title or (
        f"Amplitude Spectrum — {spec.window_name.title()} window, "
        f"N={spec.N}, df={spec.df:.1f} Hz"
    )
    ax.set_title(_title, fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Window comparison
# ---------------------------------------------------------------------------


def plot_window_comparison(
    N: int = 512,
    figsize: tuple[float, float] = (13, 10),
) -> plt.Figure:
    """Plot a comparison of all supported windows in time and frequency domains.

    Args:
        N:       Window length.
        figsize: Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure`` with 2 rows × n_windows columns.

    Example:
        >>> fig = plot_window_comparison(N=512)
        >>> fig.savefig("windows.png", dpi=150)
    """
    windows = compare_windows(N)
    names = list(windows.keys())
    n = len(names)
    colors = _WINDOW_COLORS[:n]

    fig, axes = plt.subplots(2, n, figsize=figsize, sharey="row")
    fig.suptitle(f"Window Function Comparison (N={N})", fontsize=13, fontweight="bold")

    n_fft = 8 * N
    freqs = np.fft.rfftfreq(n_fft)  # normalised [0, 0.5]

    for idx, (name, win, color) in enumerate(zip(names, windows.values(), colors)):
        ax_time = axes[0, idx]
        ax_freq = axes[1, idx]

        # Time-domain
        ax_time.plot(win.coefficients, color=color, linewidth=1.0)
        ax_time.set_title(name.replace("-", "-\n"), fontsize=8, fontweight="bold")
        ax_time.set_ylim(-0.1, 1.15)
        ax_time.set_xlabel("Sample", fontsize=7)
        if idx == 0:
            ax_time.set_ylabel("Amplitude", fontsize=9)
        ax_time.tick_params(labelsize=7)
        ax_time.text(
            0.05,
            0.92,
            f"ENBW={win.enbw:.2f}",
            transform=ax_time.transAxes,
            fontsize=6.5,
            color=_DARK,
        )

        # Frequency-domain (log magnitude)
        padded = np.zeros(n_fft)
        padded[:N] = win.coefficients
        W = np.abs(np.fft.rfft(padded))
        W_db = 20.0 * np.log10(np.where(W > 0, W, 1e-15) / np.max(W))
        ax_freq.plot(freqs, W_db, color=color, linewidth=0.9)
        ax_freq.set_ylim(-130, 5)
        ax_freq.set_xlim(0, 0.3)
        ax_freq.set_xlabel("Norm. Freq.", fontsize=7)
        if idx == 0:
            ax_freq.set_ylabel("Magnitude [dB]", fontsize=9)
        ax_freq.axhline(-6, color=_GREY, linestyle=":", linewidth=0.5)
        ax_freq.text(
            0.05,
            0.08,
            f"SLL≈{win.side_lobe_level_db:.0f} dBc",
            transform=ax_freq.transAxes,
            fontsize=6.5,
            color=_DARK,
        )
        ax_freq.tick_params(labelsize=7)
        ax_freq.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. ADC metrics summary
# ---------------------------------------------------------------------------


def plot_adc_metrics(
    metrics: ADCMetrics,
    spec: Optional[PowerSpectrum] = None,
    figsize: tuple[float, float] = (13, 8),
) -> plt.Figure:
    """Plot a comprehensive ADC spectral analysis dashboard.

    Shows: (1) annotated spectrum with harmonic markers, (2) metric bar chart,
    (3) harmonic amplitude waterfall, (4) summary text box.

    Args:
        metrics: :class:`~sigproc.metrics.ADCMetrics` from :func:`adc_metrics`.
        spec:    Optional pre-computed spectrum for the spectrum panel.
                 If ``None``, the metrics panel is shown without the spectrum.
        figsize: Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure``

    Example:
        >>> m = adc_metrics(x, fs=1e6, f_signal=100e3)
        >>> spec = compute_spectrum(x, fs=1e6, window=m.window_used)
        >>> fig = plot_adc_metrics(m, spec)
        >>> fig.savefig("adc_analysis.png", dpi=150)
    """
    fig = plt.figure(figsize=figsize)
    fig.suptitle("ADC Spectral Performance Analysis", fontsize=13, fontweight="bold")

    # Layout
    if spec is not None:
        gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)
        ax_spec = fig.add_subplot(gs[0, :])
        ax_bar = fig.add_subplot(gs[1, 0])
        ax_harm = fig.add_subplot(gs[1, 1])
    else:
        gs = fig.add_gridspec(1, 2, wspace=0.4)
        ax_bar = fig.add_subplot(gs[0, 0])
        ax_harm = fig.add_subplot(gs[0, 1])

    # (A) Spectrum panel
    if spec is not None:
        ax = ax_spec
        freqs_khz = spec.frequencies / 1e3
        ax.plot(freqs_khz, spec.amplitude_db, color=_BLUE, linewidth=0.8)

        # Signal
        sig_bin = metrics.signal_bin
        ax.axvline(
            spec.frequencies[sig_bin] / 1e3,
            color=_RED,
            linestyle="--",
            linewidth=1.0,
            label=f"Signal ({metrics.signal_freq_hz / 1e3:.3f} kHz)",
        )

        # Harmonics
        for h in metrics.harmonics:
            ax.axvline(
                h["frequency_hz"] / 1e3,
                color=_ORANGE,
                linestyle=":",
                linewidth=0.8,
                alpha=0.9,
            )
            ax.text(
                h["frequency_hz"] / 1e3,
                -5,
                f"H{h['order']}",
                fontsize=7,
                color=_ORANGE,
                ha="center",
            )

        # Noise floor line
        ax.axhline(
            metrics.noise_floor_db,
            color=_GREY,
            linestyle="--",
            linewidth=0.7,
            alpha=0.7,
            label=f"Noise floor ({metrics.noise_floor_db:.1f} dBc)",
        )

        ax.set_xlabel("Frequency [kHz]", fontsize=10)
        ax.set_ylabel("Amplitude [dBc]", fontsize=10)
        ax.set_ylim(-130, 5)
        ax.set_xlim(0, spec.fs / 2 / 1e3)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3, linewidth=0.4)
        ax.set_title(f"One-sided Spectrum (window: {metrics.window_used})", fontsize=10)

    # (B) Metric bar chart
    metric_names = ["SNR", "SFDR", "SINAD", "|THD|"]
    metric_values = [
        metrics.snr_db,
        metrics.sfdr_dbc,
        metrics.sinad_db,
        abs(metrics.thd_db),
    ]
    colors_bar = [_BLUE, _GREEN, _PURPLE, _RED]
    bars = ax_bar.barh(
        metric_names, metric_values, color=colors_bar, alpha=0.8, edgecolor="white"
    )
    for bar, val in zip(bars, metric_values):
        ax_bar.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} dB",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax_bar.set_xlabel("Value [dB]", fontsize=10)
    ax_bar.set_title(f"Metrics Summary  |  ENOB = {metrics.enob:.2f} bits", fontsize=10)
    ax_bar.grid(True, axis="x", alpha=0.3)
    ax_bar.set_xlim(0, max(metric_values) * 1.25)

    # (C) Harmonic waterfall
    if metrics.harmonics:
        h_orders = [f"H{h['order']}" for h in metrics.harmonics]
        h_amps = [h["amplitude_db"] for h in metrics.harmonics]
        bars2 = ax_harm.bar(
            h_orders, h_amps, color=_ORANGE, alpha=0.8, edgecolor="white"
        )
        for bar, val in zip(bars2, h_amps):
            ax_harm.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax_harm.set_ylabel("Amplitude [dBc]", fontsize=10)
        ax_harm.set_title("Harmonic Amplitudes", fontsize=10)
        ax_harm.grid(True, axis="y", alpha=0.3)
        ax_harm.invert_yaxis()
    else:
        ax_harm.text(
            0.5,
            0.5,
            "No harmonics detected",
            ha="center",
            va="center",
            transform=ax_harm.transAxes,
            fontsize=11,
            color=_GREY,
        )
        ax_harm.set_title("Harmonic Amplitudes", fontsize=10)

    return fig


# ---------------------------------------------------------------------------
# 4. SNR vs Input Frequency sweep
# ---------------------------------------------------------------------------


def plot_snr_vs_frequency(
    x_gen,
    fs: float,
    freq_range: tuple[float, float],
    n_points: int = 20,
    window: str = "hann",
    figsize: tuple[float, float] = (9, 5),
) -> plt.Figure:
    """Plot SNR as a function of input signal frequency.

    Args:
        x_gen:      Callable ``f(freq_hz) -> np.ndarray`` that returns a signal
                    at the given frequency.  E.g. a lambda that generates a
                    sine wave with added noise.
        fs:         Sample rate [Hz].
        freq_range: ``(f_min, f_max)`` in Hz.
        n_points:   Number of frequency points to sweep.
        window:     Window function name.
        figsize:    Figure size in inches.

    Returns:
        ``matplotlib.figure.Figure``

    Example:
        >>> import numpy as np
        >>> from sigproc.plotting import plot_snr_vs_frequency
        >>> N = 2048
        >>> fs = 1e6
        >>> rng = np.random.default_rng(0)
        >>> def gen(f):
        ...     t = np.arange(N) / fs
        ...     return 0.9 * np.sin(2 * np.pi * f * t) + rng.normal(0, 0.01, N)
        >>> fig = plot_snr_vs_frequency(gen, fs=1e6, freq_range=(10e3, 450e3))
        >>> fig.savefig("snr_vs_freq.png", dpi=150)
    """
    from .metrics import compute_snr

    freqs = np.linspace(freq_range[0], freq_range[1], n_points)
    snr_values = []
    for f in freqs:
        sig = x_gen(f)
        try:
            snr = compute_snr(sig, fs=fs, f_signal=f, window=window)
        except Exception:
            snr = float("nan")
        snr_values.append(snr)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        freqs / 1e3,
        snr_values,
        color=_BLUE,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="SNR",
    )
    ax.axhline(
        np.nanmean(snr_values),
        color=_RED,
        linestyle="--",
        linewidth=0.9,
        label=f"Mean: {np.nanmean(snr_values):.1f} dB",
    )
    ax.set_xlabel("Input Frequency [kHz]", fontsize=11)
    ax.set_ylabel("SNR [dB]", fontsize=11)
    ax.set_title(f"SNR vs. Input Frequency  (window: {window})", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
