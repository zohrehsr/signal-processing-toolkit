# Signal Processing Toolkit (`sigproc`)

[![CI](https://github.com/Zohrehsr/signal-processing-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Zohrehsr/signal-processing-toolkit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python library for windowed FFT spectral analysis and IEEE Std 1241-2010 dynamic performance evaluation of Analog-to-Digital Converters (ADCs). Designed to provide reproducible, publication-grade characterization of SNR, SFDR, SINAD, THD, and ENOB from simulated or measured time-domain waveforms.

---

## Motivation

Evaluating high-resolution and VCO-based ADCs requires careful control over spectral leakage, coherent vs. non-coherent sampling, and window correction factors. Relying on ad-hoc FFT scripts often introduces subtle errors in noise-floor integration or scalloping loss.

`sigproc` implements a clean, tested DSP layer aligned with **IEEE Std 1241-2010** and **IEEE Std 1057-2007**, serving as the spectral evaluation backbone for behavioral mixed-signal simulations and machine-learning post-distortion calibration workflows.

---

## Key Capabilities

| Module | Scope |
|---|---|
| `sigproc.windows` | Standard spectral windows (`rectangular`, `hann`, `hamming`, `blackman`, `blackman-harris`, `flat-top`, `nuttall`, `kaiser`) with exact Coherent Power Gain (CPG), Equivalent Noise Bandwidth (ENBW), and side-lobe level characterization. |
| `sigproc.spectral` | One-sided amplitude-corrected FFT power spectra, Welch Power Spectral Density (PSD) estimation, and automated harmonic peak detection. |
| `sigproc.metrics` | Unified `adc_metrics()` solver and standalone functions for SNR, SFDR, SINAD, THD, ENOB, and noise-floor estimation with configurable main-lobe guard bands. |
| `sigproc.plotting` | Matplotlib routines for annotated one-sided spectra, window time/frequency comparisons, four-panel ADC performance dashboards, and SNR-vs-frequency sweeps. |

---

## Mathematical Formulations (IEEE Std 1241-2010)

### 1. Window Equivalent Noise Bandwidth (ENBW)

For an $N$-point window $w[n]$, the equivalent noise bandwidth in frequency bins is:

$$\text{ENBW} = \frac{N \sum_{n=0}^{N-1} w[n]^2}{\left(\sum_{n=0}^{N-1} w[n]\right)^2} \quad [\text{bins}]$$

### 2. Signal-to-Noise-and-Distortion Ratio (SINAD) & ENOB

Integrating signal power across the window main lobe and separating harmonic tones ($H_2 \dots H_n$) from the broadband noise floor:

$$\text{SINAD} = 10 \log_{10} \left( \frac{P_{\text{signal}}}{P_{\text{noise}} + P_{\text{harmonics}}} \right) \quad [\text{dB}]$$

$$\text{ENOB} = \frac{\text{SINAD}_{\text{dB}} - 1.76}{6.02} \quad [\text{bits}]$$

### 3. Spurious-Free Dynamic Range (SFDR)

$$\text{SFDR} = A_{\text{signal}} - A_{\text{worst spur}} \quad [\text{dBc}]$$

where $A_{\text{worst spur}}$ is the highest spectral component excluding DC and the fundamental main lobe.

---

## Architecture & Design Notes

* **Main-Lobe Power Integration:** Under non-coherent sampling, a pure tone spreads energy across adjacent FFT bins according to the window's main-lobe shape. Rather than sampling a single peak bin (which introduces scalloping error), `adc_metrics()` integrates signal power across `[signal_bin - guard, signal_bin + guard]` before computing SNR and SINAD.
* **Window Selection Trade-Offs:** For non-coherent ADC testing, `blackman-harris` ($-92\text{ dBc}$ side-lobe level, $\text{ENBW} \approx 2.004\text{ bins}$) is recommended over `hann` ($-31.5\text{ dBc}$) to prevent spectral leakage from masking the true quantization/thermal noise floor.
* **Decoupled `src`-Layout:** Source code is isolated under `src/sigproc/` with `pyproject.toml` packaging and strict `ruff` formatting.

---

## Installation

```bash
git clone https://github.com/Zohrehsr/signal-processing-toolkit.git
cd signal-processing-toolkit

# Editable install
pip install -e .

# With development and testing tools (pytest, pytest-cov, ruff)
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Spectral Evaluation & ADC Metrics

```python
import numpy as np
from sigproc import adc_metrics, compute_spectrum

fs, N = 1e6, 4096
t = np.arange(N) / fs
rng = np.random.default_rng(42)

# 100 kHz tone with 2nd/3rd harmonic distortion and additive noise
x = (
    0.9 * np.sin(2 * np.pi * 100e3 * t)
    + 0.0072 * np.sin(2 * np.pi * 200e3 * t)
    + 0.0036 * np.sin(2 * np.pi * 300e3 * t)
    + rng.normal(0, 1e-3, N)
)

spec = compute_spectrum(x, fs=fs, window="blackman-harris")
metrics = adc_metrics(x, fs=fs, f_signal=100e3, window="blackman-harris", n_harmonics=6)
print(metrics.summary())
```

### 2. Window Characterization

```python
from sigproc.windows import get_window, list_windows

for name in list_windows():
    w = get_window(name, N=1024)
    print(f"{name:18s}  ENBW={w.enbw:.4f}  SLL={w.side_lobe_level_db:.1f} dBc")
```

| Window | ENBW [bins] | Side-Lobe Level | Primary Application |
|---|---|---|---|
| `rectangular` | 1.000 | $-13.3\text{ dBc}$ | Coherent integer-cycle sampling |
| `hann` | 1.500 | $-31.5\text{ dBc}$ | General-purpose spectral analysis |
| `hamming` | 1.363 | $-41.0\text{ dBc}$ | Narrowband tone separation |
| `blackman` | 1.727 | $-58.1\text{ dBc}$ | Moderate dynamic range |
| `blackman-harris` | 2.004 | $-92.0\text{ dBc}$ | High-resolution ADC evaluation (IEEE 1241) |
| `flat-top` | 3.819 | $-93.0\text{ dBc}$ | Precision amplitude calibration |
| `nuttall` | 2.021 | $-98.0\text{ dBc}$ | Maximum side-lobe suppression |
| `kaiser` | tunable ($\beta$) | tunable | Custom resolution vs. leakage trade-off |

### 3. Running the Full Example

```bash
python examples/adc_spectral_analysis.py
```

Generates annotated spectrum, window comparison, ADC dashboard, and SNR-vs-frequency sweep figures under `examples/output/`.

---

## Verification & Testing

```bash
pytest
pytest --cov=sigproc --cov-report=term-missing
```

All 78 unit tests cover window properties (CPG, ENBW), FFT Parseval/amplitude consistency, peak detection, and IEEE 1241 ADC metric monotonicity across Python 3.10, 3.11, and 3.12 via GitHub Actions CI.

---

## Project Structure

```
signal-processing-toolkit/
├── .github/workflows/ci.yml
├── examples/
│   └── adc_spectral_analysis.py
├── src/sigproc/
│   ├── __init__.py
│   ├── windows.py      # Window functions and CPG/ENBW/SLL metrics
│   ├── spectral.py     # One-sided FFT, Welch PSD, and peak finder
│   ├── metrics.py      # SNR, SFDR, SINAD, THD, ENOB (IEEE Std 1241)
│   └── plotting.py     # Matplotlib visualization routines
├── tests/
│   ├── __init__.py
│   ├── test_windows.py
│   ├── test_spectral.py
│   └── test_metrics.py
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Research Roadmap

This repository is Phase III of an open-source behavioral modeling framework for analog and mixed-signal integrated circuits:

- [x] **Phase I:** [analog-circuit-simulator](https://github.com/zohrehsr/analog-circuit-simulator) — Continuous-time $s$-domain passive RC, RL, and RLC network analysis.
- [x] **Phase II:** [pll-behavioral-model](https://github.com/Zohrehsr/pll-behavioral-model) — Phase-domain PLL transient lockup, Bode stability, and charge-pump non-idealities.
- [x] **Phase III:** `signal-processing-toolkit` — Windowed FFT and IEEE 1241 ADC dynamic performance metrics.
- [ ] **Phase IV:** `vco-adc-simulator` — Open-loop and closed-loop VCO-based ADC behavioral modeling.
- [ ] **Phase V:** `vco-adc-ml-calibration` — Machine-learning post-distortion calibration for VCO-based ADCs.

---

## Standards & References

1. IEEE Std 1241-2010, *IEEE Standard for Terminology and Test Methods for Analog-to-Digital Converters*.
2. IEEE Std 1057-2007, *IEEE Standard for Digitizing Waveform Recorders*.
3. F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," *Proceedings of the IEEE*, vol. 66, no. 1, pp. 51–83, Jan. 1978.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Zohreh Sedighrad**  
M.Sc. in Integrated Circuits (Electronic Engineering)  
Research Focus: VCO-based ADC Calibration Using PLL and Machine Learning
