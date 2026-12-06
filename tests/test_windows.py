"""Unit tests for sigproc.windows module."""

import numpy as np
import pytest

from sigproc.windows import WindowFunction, compare_windows, get_window, list_windows


class TestListWindows:
    def test_returns_list(self):
        result = list_windows()
        assert isinstance(result, list)
        assert len(result) >= 7

    def test_contains_standard_windows(self):
        windows = list_windows()
        for name in ["rectangular", "hann", "hamming", "blackman", "kaiser"]:
            assert name in windows


class TestGetWindow:
    @pytest.mark.parametrize(
        "name",
        [
            "rectangular",
            "hann",
            "hamming",
            "blackman",
            "blackman-harris",
            "flat-top",
            "nuttall",
            "kaiser",
        ],
    )
    def test_all_windows_create_successfully(self, name):
        w = get_window(name, N=256)
        assert isinstance(w, WindowFunction)
        assert len(w.coefficients) == 256

    def test_invalid_name_raises(self):
        with pytest.raises(ValueError, match="Unknown window"):
            get_window("nonexistent_window", N=64)

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError):
            get_window("hann", N=0)

    def test_rectangular_coefficients_are_ones(self):
        w = get_window("rectangular", N=100)
        np.testing.assert_allclose(w.coefficients, np.ones(100))

    def test_hann_endpoints_are_zero(self):
        w = get_window("hann", N=128)
        # scipy hann window: endpoints are 0 for even N (periodic)
        assert w.coefficients[0] == pytest.approx(0.0, abs=1e-10)

    def test_coherent_gain_range(self):
        for name in list_windows():
            w = get_window(name, N=256)
            assert 0.0 < w.coherent_gain <= 1.0 + 1e-9, (
                f"CPG out of range for {name}: {w.coherent_gain}"
            )

    def test_enbw_rectangular_is_one(self):
        w = get_window("rectangular", N=512)
        assert w.enbw == pytest.approx(1.0, rel=1e-3)

    def test_enbw_hann_is_1_5(self):
        w = get_window("hann", N=1024)
        assert w.enbw == pytest.approx(1.5, rel=1e-2)

    def test_kaiser_different_beta(self):
        w1 = get_window("kaiser", N=256, beta=4.0)
        w2 = get_window("kaiser", N=256, beta=12.0)
        # Higher beta → lower coherent gain (wider main lobe, more weight at edges)
        assert not np.allclose(w1.coefficients, w2.coefficients)

    def test_len_dunder(self):
        w = get_window("hann", N=100)
        assert len(w) == 100


class TestWindowFunctionMethods:
    def test_apply_multiplies_correctly(self):
        N = 64
        w = get_window("hann", N=N)
        x = np.ones(N)
        result = w.apply(x)
        np.testing.assert_allclose(result, w.coefficients)

    def test_apply_wrong_length_raises(self):
        w = get_window("hann", N=64)
        with pytest.raises(ValueError, match="length"):
            w.apply(np.ones(32))

    def test_amplitude_correction_is_reciprocal(self):
        w = get_window("hann", N=256)
        assert w.amplitude_correction() == pytest.approx(1.0 / w.coherent_gain)

    def test_power_correction_is_reciprocal_squared(self):
        w = get_window("blackman", N=256)
        expected = 1.0 / (w.incoherent_gain**2)
        assert w.power_correction() == pytest.approx(expected)


class TestCompareWindows:
    def test_returns_dict_of_all_windows(self):
        result = compare_windows(N=128)
        assert isinstance(result, dict)
        assert set(result.keys()) == set(list_windows())

    def test_all_values_are_window_functions(self):
        result = compare_windows(N=64)
        for v in result.values():
            assert isinstance(v, WindowFunction)
