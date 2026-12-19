"""Unit tests for the smoothing filters."""

import unittest

import numpy as np
from scipy.signal import savgol_filter

from smoothing_filters import IdentityFilter, MovingAverageFilter, SavitzkyGolayFilter


class TestGlucoseFilterValidation(unittest.TestCase):
    def test_negative_window_pre_raises(self):
        with self.assertRaises(ValueError):
            MovingAverageFilter(window_pre=-1, window_post=5)

    def test_negative_window_post_raises(self):
        with self.assertRaises(ValueError):
            MovingAverageFilter(window_pre=5, window_post=-1)

    def test_window_size_is_pre_plus_post_plus_one(self):
        glucose_filter = MovingAverageFilter(window_pre=3, window_post=7)
        self.assertEqual(glucose_filter.window, 11)


class TestSavitzkyGolayFilter(unittest.TestCase):
    def test_symmetric_window_matches_scipy(self):
        rng = np.random.default_rng(seed=1)
        glucose_signal = 150 + np.cumsum(rng.normal(scale=3, size=120))
        glucose_filter = SavitzkyGolayFilter(window_pre=4, window_post=4, polyorder=3)
        np.testing.assert_allclose(
            glucose_filter.smooth(glucose_signal),
            savgol_filter(glucose_signal, window_length=9, polyorder=3),
            atol=1e-8,
        )

    def test_asymmetric_window_reproduces_polynomial(self):
        # A quadratic signal is reproduced exactly by a polyorder-2 fit, whatever the window
        sample_indexes = np.arange(60, dtype=float)
        glucose_signal = 100 + 2.0 * sample_indexes - 0.03 * sample_indexes ** 2
        glucose_filter = SavitzkyGolayFilter(window_pre=6, window_post=0, polyorder=2)
        np.testing.assert_allclose(glucose_filter.smooth(glucose_signal), glucose_signal, atol=1e-7)

    def test_trailing_window_ignores_later_samples(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=6, window_post=0, polyorder=2)
        rng = np.random.default_rng(seed=2)
        glucose_signal = 150 + np.cumsum(rng.normal(scale=3, size=80))
        altered_signal = glucose_signal.copy()
        altered_signal[50:] += 40.0
        np.testing.assert_allclose(
            glucose_filter.smooth(glucose_signal)[10:50],
            glucose_filter.smooth(altered_signal)[10:50],
            atol=1e-8,
        )

    def test_signal_shorter_than_window_raises(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        with self.assertRaises(ValueError):
            glucose_filter.smooth(np.linspace(100, 120, 8))

    def test_window_smaller_than_polyorder_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayFilter(window_pre=1, window_post=1, polyorder=5)

    def test_output_shape_matches_input(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        glucose_signal = np.linspace(100, 200, 100)
        filtered_signal = glucose_filter.smooth(glucose_signal)
        self.assertEqual(filtered_signal.shape, glucose_signal.shape)

    def test_constant_signal_is_unchanged(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        glucose_signal = np.full(100, 150.0)
        filtered_signal = glucose_filter.smooth(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_linear_signal_is_unchanged(self):
        # SavGol with polyorder >= 1 reproduces linear signals exactly
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5, polyorder=2)
        glucose_signal = np.linspace(80, 280, 200)
        filtered_signal = glucose_filter.smooth(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-8)

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(seed=0)
        clean_signal = np.sin(np.linspace(0, 4 * np.pi, 300)) * 50 + 150
        noisy_signal = clean_signal + rng.normal(scale=10, size=clean_signal.shape)
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        filtered_signal = glucose_filter.smooth(noisy_signal)
        self.assertLess(
            np.std(filtered_signal - clean_signal),
            np.std(noisy_signal - clean_signal),
        )


class TestMovingAverageFilter(unittest.TestCase):
    def test_output_shape_matches_input(self):
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        glucose_signal = np.linspace(100, 200, 100)
        filtered_signal = glucose_filter.smooth(glucose_signal)
        self.assertEqual(filtered_signal.shape, glucose_signal.shape)

    def test_constant_signal_is_unchanged(self):
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        glucose_signal = np.full(100, 120.0)
        filtered_signal = glucose_filter.smooth(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_asymmetric_window_accepted(self):
        glucose_filter = MovingAverageFilter(window_pre=2, window_post=8)
        glucose_signal = np.ones(50) * 100.0
        filtered_signal = glucose_filter.smooth(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_known_average_interior_point(self):
        # signal = [1, 2, 3, 4, 5], window_pre=1, window_post=1
        # point at index 2: mean([2, 3, 4]) = 3.0
        glucose_filter = MovingAverageFilter(window_pre=1, window_post=1)
        glucose_signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        filtered_signal = glucose_filter.smooth(glucose_signal)
        self.assertAlmostEqual(filtered_signal[2], 3.0)

    def test_boundary_clipping_left(self):
        # At index 0 with window_pre=2, only index 0 and 1 are available
        glucose_filter = MovingAverageFilter(window_pre=2, window_post=0)
        glucose_signal = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        filtered_signal = glucose_filter.smooth(glucose_signal)
        self.assertAlmostEqual(filtered_signal[0], 10.0)  # only itself

    def test_boundary_clipping_right(self):
        # At last index with window_post=2, only last element is available
        glucose_filter = MovingAverageFilter(window_pre=0, window_post=2)
        glucose_signal = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        filtered_signal = glucose_filter.smooth(glucose_signal)
        self.assertAlmostEqual(filtered_signal[-1], 50.0)  # only itself

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(seed=0)
        clean_signal = np.sin(np.linspace(0, 4 * np.pi, 300)) * 50 + 150
        noisy_signal = clean_signal + rng.normal(scale=10, size=clean_signal.shape)
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        filtered_signal = glucose_filter.smooth(noisy_signal)
        self.assertLess(
            np.std(filtered_signal - clean_signal),
            np.std(noisy_signal - clean_signal),
        )


class TestIdentityFilter(unittest.TestCase):
    def test_signal_is_unchanged(self):
        glucose_signal = np.array([80.0, 120.0, 200.0])
        np.testing.assert_array_equal(IdentityFilter().smooth(glucose_signal), glucose_signal)

    def test_returns_a_copy(self):
        glucose_signal = np.array([80.0, 120.0, 200.0])
        self.assertIsNot(IdentityFilter().smooth(glucose_signal), glucose_signal)


if __name__ == "__main__":
    unittest.main()
