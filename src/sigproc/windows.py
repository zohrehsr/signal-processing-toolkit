"""Window functions for spectral analysis.

Windowing reduces spectral leakage when computing the FFT of a finite-length
signal that is not an integer number of periods.

Each window is characterised by three key metrics:

* **Coherent power gain (CPG)**: DC gain of the window, used to correct
  the amplitude of spectral peaks.
* **Incoherent power gain (IPG)**: RMS gain, used to correct the noise
  floor level.
* **Equivalent noise bandwidth (ENBW)**: effective bandwidth of the
  spectral bin in units of the FFT bin width (1/N·fs).

Usage
-----
>>> import numpy as np
>>> from sigproc.windows import get_window
>>> w = get_window("hann", N=1024)
>>> print(f"ENBW = {w.enbw:.4f} bins")
>>> samples = w.apply(signal)   # multiply signal by window coefficients

Supported windows
-----------------
``"rectangular"``, ``"hann"``, ``"hamming"``, ``"blackman"``,
``"blackman-harris"``, ``"flat-top"``, ``"kaiser"`` (requires beta parameter),
``"nuttall"``
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal as _signal

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class WindowFunction:
    """Container for a window function and its spectral characteristics.

    Attributes:
        name: Window name (e.g. ``"hann"``).
        coefficients: 1-D numpy array of window coefficients, length N.
        coherent_gain: Sum of coefficients / N  (amplitude correction factor).
        incoherent_gain: RMS of coefficients  (power correction factor).
        enbw: Equivalent noise bandwidth [bins].
        side_lobe_level_db: Approximate peak side-lobe level [dBc].
    """

    name: str
    coefficients: np.ndarray
    coherent_gain: float
    incoherent_gain: float
    enbw: float
    side_lobe_level_db: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Multiply signal *x* element-wise by the window coefficients.

        Args:
            x: Input signal array, same length as :attr:`coefficients`.

        Returns:
            Windowed signal array.

        Raises:
            ValueError: If len(x) != len(coefficients).
        """
        if len(x) != len(self.coefficients):
            raise ValueError(
                f"Signal length {len(x)} does not match window length "
                f"{len(self.coefficients)}."
            )
        return x * self.coefficients

    def amplitude_correction(self) -> float:
        """Return the amplitude correction factor 1/CPG.

        Multiply FFT magnitudes by this factor to recover true amplitudes.
        """
        return 1.0 / self.coherent_gain

    def power_correction(self) -> float:
        """Return the power correction factor 1/IPG².

        Multiply power spectral densities by this factor to correct for
        window power loss.
        """
        return 1.0 / (self.incoherent_gain**2)

    def __len__(self) -> int:
        return len(self.coefficients)

    def __repr__(self) -> str:
        return (
            f"WindowFunction(name='{self.name}', N={len(self.coefficients)}, "
            f"CPG={self.coherent_gain:.4f}, ENBW={self.enbw:.4f} bins, "
            f"SLL={self.side_lobe_level_db:.1f} dBc)"
        )


# ---------------------------------------------------------------------------
# Side-lobe lookup (approximate values from literature)
# ---------------------------------------------------------------------------
_SIDE_LOBE_DB: dict[str, float] = {
    "rectangular": -13.3,
    "hann": -31.5,
    "hamming": -41.0,
    "blackman": -58.1,
    "blackman-harris": -92.0,
    "flat-top": -93.0,
    "nuttall": -98.0,
    "kaiser": -40.0,  # depends on beta
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_window(
    name: str,
    N: int,
    beta: float = 8.6,
) -> WindowFunction:
    """Create a named window function of length *N*.

    Args:
        name: Window name (case-insensitive). One of:
            ``"rectangular"``, ``"hann"``, ``"hamming"``,
            ``"blackman"``, ``"blackman-harris"``, ``"flat-top"``,
            ``"kaiser"``, ``"nuttall"``.
        N: Number of samples (window length).
        beta: Kaiser window shape parameter.  Only used when
            ``name == "kaiser"``.  Higher beta → more side-lobe
            suppression, broader main lobe.  Typical: 6–14.

    Returns:
        A :class:`WindowFunction` instance.

    Raises:
        ValueError: If *name* is not recognised or *N* < 1.

    Example:
        >>> w = get_window("hann", 1024)
        >>> len(w.coefficients)
        1024
        >>> round(w.enbw, 4)
        1.5
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")

    name_lower = name.lower().replace("_", "-")
    _map = {
        "rectangular": "boxcar",
        "rect": "boxcar",
        "hann": "hann",
        "hanning": "hann",
        "hamming": "hamming",
        "blackman": "blackman",
        "blackman-harris": "blackmanharris",
        "flat-top": "flattop",
        "flattop": "flattop",
        "nuttall": "nuttall",
        "kaiser": ("kaiser", beta),
    }

    if name_lower not in _map:
        raise ValueError(f"Unknown window '{name}'. Available: {list_windows()}")

    scipy_key = _map[name_lower]
    if isinstance(scipy_key, tuple):
        coeffs = _signal.get_window(scipy_key, N, fftbins=False)
    else:
        coeffs = _signal.get_window(scipy_key, N, fftbins=False)

    # Compute gains
    cpg = float(np.mean(coeffs))
    ipg = float(np.sqrt(np.mean(coeffs**2)))

    # ENBW = N * sum(w²) / sum(w)²
    enbw = float(N * np.sum(coeffs**2) / np.sum(coeffs) ** 2)

    sll = _SIDE_LOBE_DB.get(name_lower, -40.0)
    if name_lower == "kaiser":
        # Approximate: SLL ≈ 2.285*(N-1)*π*beta/N based on Kaiser window
        sll = -2.285 * (N - 1) * math.pi * beta / N
        sll = max(-120.0, min(-13.0, sll))

    return WindowFunction(
        name=name,
        coefficients=coeffs,
        coherent_gain=cpg,
        incoherent_gain=ipg,
        enbw=enbw,
        side_lobe_level_db=sll,
    )


def list_windows() -> list[str]:
    """Return a list of all supported window names.

    Returns:
        Sorted list of window name strings.
    """
    return sorted(
        [
            "rectangular",
            "hann",
            "hamming",
            "blackman",
            "blackman-harris",
            "flat-top",
            "kaiser",
            "nuttall",
        ]
    )


def compare_windows(N: int = 512) -> dict[str, WindowFunction]:
    """Create all supported windows of length *N* for comparison.

    Args:
        N: Window length.

    Returns:
        Dict mapping window name → :class:`WindowFunction`.

    Example:
        >>> windows = compare_windows(512)
        >>> for name, w in windows.items():
        ...     print(f"{name:20s} ENBW={w.enbw:.3f}")
    """
    return {name: get_window(name, N) for name in list_windows()}
