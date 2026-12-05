"""ADC Spectral Analysis — Comprehensive Example.

This script demonstrates the full capabilities of the signal-processing-toolkit
in an ADC evaluation workflow:

  1. Generate a realistic ADC output signal (sine + harmonics + noise).
  2. Compute the FFT spectrum with windowing and amplitude correction.
  3. Calculate ADC performance metrics: SNR, SFDR, SINAD, ENOB, THD.
  4. Compare window functions for spectral leakage.
  5. Sweep SNR vs. input frequency.
  6. Export publication-quality figures.

Run:
    python examples/adc_spectral_analysis.py

Output:
    examples/output/01_spectrum.png
    examples/output/02_window_comparison.png
    examples/output/03_adc_dashboard.png
    examples/output/04_snr_vs_freq.png
"""

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Headless backend for CI / script execution
import matplotlib.pyplot as plt

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sigproc import adc_metrics, compute_spectrum
from sigproc.plotting import (
    plot_adc_metrics,
    plot_snr_vs_frequency,
    plot_spectrum,
    plot_window_comparison,
)
from sigproc.windows import get_window, list_windows

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Parameters — mimic a 12-bit 1 MSPS ADC under test
# ============================================================
FS = 1_000_000.0       # 1 MHz sample rate
F_SIG = 100_000.0      # 100 kHz input sinusoid
N = 4096               # Number of samples (coherent: 4096)
AMPLITUDE = 0.9        # 90% of full scale
NOISE_STD = 0.001      # Additive white Gaussian noise (sigma)
THD2 = 0.008           # H2 amplitude (0.8 % of fundamental)
THD3 = 0.004           # H3 amplitude (0.4 % of fundamental)

RNG = np.random.default_rng(42)


def generate_adc_signal(
    fs: float = FS,
    f_sig: float = F_SIG,
    N: int = N,
    amplitude: float = AMPLITUDE,
    noise_std: float = NOISE_STD,
    thd2: float = THD2,
    thd3: float = THD3,
) -> np.ndarray:
    """Generate a realistic ADC output signal with harmonics and noise."""
    t = np.arange(N) / fs
    signal = (
        amplitude * np.sin(2 * np.pi * f_sig * t)
        + thd2 * amplitude * np.sin(2 * np.pi * 2 * f_sig * t)
        + thd3 * amplitude * np.sin(2 * np.pi * 3 * f_sig * t)
        + RNG.normal(0, noise_std, N)
    )
    return signal


# ============================================================
# 1. Spectrum with Blackman-Harris window
# ============================================================
print("=" * 60)
print("  Signal Processing Toolkit — ADC Analysis Example")
print("=" * 60)
print(f"\n  Sample rate   : {FS/1e6:.1f} MHz")
print(f"  Signal freq   : {F_SIG/1e3:.1f} kHz")
print(f"  FFT length    : {N} points")
print(f"  Noise std     : {NOISE_STD:.4f}")
print(f"  H2            : {THD2*100:.1f}%  ({20*np.log10(THD2):.1f} dBc)")
print(f"  H3            : {THD3*100:.1f}%  ({20*np.log10(THD3):.1f} dBc)")

x = generate_adc_signal()

spec_bh = compute_spectrum(x, fs=FS, window="blackman-harris")
print(f"\n[1] Spectrum computed — peak at {spec_bh.peak_frequency/1e3:.2f} kHz")

fig1 = plot_spectrum(
    spec_bh,
    title="ADC Output Spectrum (Blackman-Harris window, N=4096)",
    highlight_harmonics=F_SIG,
    n_harmonics=5,
)
path1 = os.path.join(OUTPUT_DIR, "01_spectrum.png")
fig1.savefig(path1, dpi=150, bbox_inches="tight")
plt.close(fig1)
print(f"    Saved: {path1}")

# ============================================================
# 2. Window comparison
# ============================================================
print("\n[2] Generating window comparison...")
fig2 = plot_window_comparison(N=512)
path2 = os.path.join(OUTPUT_DIR, "02_window_comparison.png")
fig2.savefig(path2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"    Saved: {path2}")

# Print ENBW table
print("\n    Window characteristics:")
print(f"    {'Name':<20} {'CPG':>7} {'ENBW':>8} {'SLL (dBc)':>12}")
print("    " + "-" * 50)
for name in list_windows():
    w = get_window(name, N=512)
    print(f"    {name:<20} {w.coherent_gain:>7.4f} {w.enbw:>8.4f} {w.side_lobe_level_db:>12.1f}")

# ============================================================
# 3. ADC metrics — full analysis
# ============================================================
print("\n[3] Computing ADC metrics (Blackman-Harris, 6 harmonics)...")
metrics_bh = adc_metrics(
    x,
    fs=FS,
    f_signal=F_SIG,
    window="blackman-harris",
    n_harmonics=6,
)
print(metrics_bh.summary())

# Compare metrics across windows
print("\n    Metrics sensitivity to window choice:")
print(f"    {'Window':<20} {'SNR':>8} {'SFDR':>8} {'SINAD':>8} {'ENOB':>8}")
print("    " + "-" * 50)
for wname in ["rectangular", "hann", "hamming", "blackman-harris", "flat-top"]:
    m = adc_metrics(x, fs=FS, f_signal=F_SIG, window=wname, n_harmonics=6)
    print(
        f"    {wname:<20} {m.snr_db:>7.2f}  {m.sfdr_dbc:>7.2f}  "
        f"{m.sinad_db:>7.2f}  {m.enob:>7.2f}"
    )

# Dashboard figure
spec_for_plot = compute_spectrum(x, fs=FS, window="blackman-harris")
fig3 = plot_adc_metrics(metrics_bh, spec=spec_for_plot)
path3 = os.path.join(OUTPUT_DIR, "03_adc_dashboard.png")
fig3.savefig(path3, dpi=150, bbox_inches="tight")
plt.close(fig3)
print(f"\n    Dashboard saved: {path3}")

# ============================================================
# 4. SNR vs Input Frequency sweep
# ============================================================
print("\n[4] Sweeping SNR vs input frequency (20 points, 10 kHz – 450 kHz)...")


def gen_at_freq(f: float) -> np.ndarray:
    """Generate ADC signal at a given input frequency."""
    return generate_adc_signal(f_sig=f)


fig4 = plot_snr_vs_frequency(
    gen_at_freq,
    fs=FS,
    freq_range=(10e3, 450e3),
    n_points=20,
    window="blackman-harris",
)
path4 = os.path.join(OUTPUT_DIR, "04_snr_vs_freq.png")
fig4.savefig(path4, dpi=150, bbox_inches="tight")
plt.close(fig4)
print(f"    Saved: {path4}")

# ============================================================
# 5. Summary
# ============================================================
print("\n" + "=" * 60)
print("  Results Summary")
print("=" * 60)
print(f"  SNR   = {metrics_bh.snr_db:.2f} dB")
print(f"  SFDR  = {metrics_bh.sfdr_dbc:.2f} dBc")
print(f"  SINAD = {metrics_bh.sinad_db:.2f} dB")
print(f"  THD   = {metrics_bh.thd_db:.2f} dBc")
print(f"  ENOB  = {metrics_bh.enob:.2f} bits")
print("\n  All figures saved to:", OUTPUT_DIR)
print("=" * 60)
