"""Unit tests for the glucose filter evaluator."""

import csv
import os
import tempfile
import unittest

import numpy as np

from evaluate import (
    IdentityPreprocessor,
    LogScalePreprocessor,
    MovingAverageFilter,
    SavitzkyGolayFilter,
    load_data,
    mean_point_distance,
)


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
    def test_asymmetric_window_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayFilter(window_pre=3, window_post=7)

    def test_window_smaller_than_polyorder_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayFilter(window_pre=1, window_post=1, polyorder=5)

    def test_output_shape_matches_input(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        glucose_signal = np.linspace(100, 200, 100)
        filtered_signal = glucose_filter.apply(glucose_signal)
        self.assertEqual(filtered_signal.shape, glucose_signal.shape)

    def test_constant_signal_is_unchanged(self):
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        glucose_signal = np.full(100, 150.0)
        filtered_signal = glucose_filter.apply(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_linear_signal_is_unchanged(self):
        # SavGol with polyorder >= 1 reproduces linear signals exactly
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5, polyorder=2)
        glucose_signal = np.linspace(80, 280, 200)
        filtered_signal = glucose_filter.apply(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-8)

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(seed=0)
        clean_signal = np.sin(np.linspace(0, 4 * np.pi, 300)) * 50 + 150
        noisy_signal = clean_signal + rng.normal(scale=10, size=clean_signal.shape)
        glucose_filter = SavitzkyGolayFilter(window_pre=5, window_post=5)
        filtered_signal = glucose_filter.apply(noisy_signal)
        self.assertLess(
            np.std(filtered_signal - clean_signal),
            np.std(noisy_signal - clean_signal),
        )


class TestMovingAverageFilter(unittest.TestCase):
    def test_output_shape_matches_input(self):
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        glucose_signal = np.linspace(100, 200, 100)
        filtered_signal = glucose_filter.apply(glucose_signal)
        self.assertEqual(filtered_signal.shape, glucose_signal.shape)

    def test_constant_signal_is_unchanged(self):
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        glucose_signal = np.full(100, 120.0)
        filtered_signal = glucose_filter.apply(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_asymmetric_window_accepted(self):
        glucose_filter = MovingAverageFilter(window_pre=2, window_post=8)
        glucose_signal = np.ones(50) * 100.0
        filtered_signal = glucose_filter.apply(glucose_signal)
        np.testing.assert_allclose(filtered_signal, glucose_signal, atol=1e-10)

    def test_known_average_interior_point(self):
        # signal = [1, 2, 3, 4, 5], window_pre=1, window_post=1
        # point at index 2: mean([2, 3, 4]) = 3.0
        glucose_filter = MovingAverageFilter(window_pre=1, window_post=1)
        glucose_signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        filtered_signal = glucose_filter.apply(glucose_signal)
        self.assertAlmostEqual(filtered_signal[2], 3.0)

    def test_boundary_clipping_left(self):
        # At index 0 with window_pre=2, only index 0 and 1 are available
        glucose_filter = MovingAverageFilter(window_pre=2, window_post=0)
        glucose_signal = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        filtered_signal = glucose_filter.apply(glucose_signal)
        self.assertAlmostEqual(filtered_signal[0], 10.0)  # only itself

    def test_boundary_clipping_right(self):
        # At last index with window_post=2, only last element is available
        glucose_filter = MovingAverageFilter(window_pre=0, window_post=2)
        glucose_signal = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        filtered_signal = glucose_filter.apply(glucose_signal)
        self.assertAlmostEqual(filtered_signal[-1], 50.0)  # only itself

    def test_smoothing_reduces_noise(self):
        rng = np.random.default_rng(seed=0)
        clean_signal = np.sin(np.linspace(0, 4 * np.pi, 300)) * 50 + 150
        noisy_signal = clean_signal + rng.normal(scale=10, size=clean_signal.shape)
        glucose_filter = MovingAverageFilter(window_pre=5, window_post=5)
        filtered_signal = glucose_filter.apply(noisy_signal)
        self.assertLess(
            np.std(filtered_signal - clean_signal),
            np.std(noisy_signal - clean_signal),
        )


class TestMeanPointDistance(unittest.TestCase):
    def test_identical_signals_give_zero(self):
        glucose_signal = np.array([100.0, 150.0, 200.0])
        self.assertAlmostEqual(mean_point_distance(glucose_signal, glucose_signal), 0.0)

    def test_known_distance(self):
        original = np.array([100.0, 200.0, 300.0])
        filtered_signal = np.array([90.0, 210.0, 290.0])
        # abs differences: 10, 10, 10 → mean = 10
        self.assertAlmostEqual(mean_point_distance(original, filtered_signal), 10.0)


class TestLoadData(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        )
        writer = csv.writer(self.temp_file)
        writer.writerow(["timestamp", "mg/dL", "data_loss"])
        writer.writerow(["2024-01-01T00:00:00+00:00", "120", "0.00"])
        writer.writerow(["2024-01-01T00:05:00+00:00", "135", "0.00"])
        writer.writerow(["2024-01-01T00:10:00+00:00", "150", "0.00"])
        self.temp_file.close()

    def tearDown(self):
        os.unlink(self.temp_file.name)

    def test_returns_numpy_array(self):
        glucose_signal = load_data(self.temp_file.name)
        self.assertIsInstance(glucose_signal, np.ndarray)

    def test_correct_values_loaded(self):
        glucose_signal = load_data(self.temp_file.name)
        np.testing.assert_array_equal(glucose_signal, [120.0, 135.0, 150.0])

    def test_correct_length(self):
        glucose_signal = load_data(self.temp_file.name)
        self.assertEqual(len(glucose_signal), 3)


class TestIdentityPreprocessor(unittest.TestCase):
    def test_forward_is_noop(self):
        glucose_signal = np.array([80.0, 120.0, 200.0])
        np.testing.assert_array_equal(
            IdentityPreprocessor().forward(glucose_signal), glucose_signal
        )

    def test_inverse_is_noop(self):
        glucose_signal = np.array([80.0, 120.0, 200.0])
        np.testing.assert_array_equal(
            IdentityPreprocessor().inverse(glucose_signal), glucose_signal
        )

    def test_roundtrip_is_identity(self):
        glucose_signal = np.array([80.0, 120.0, 200.0])
        preprocessor = IdentityPreprocessor()
        np.testing.assert_array_equal(
            preprocessor.inverse(preprocessor.forward(glucose_signal)), glucose_signal
        )


class TestLogScalePreprocessor(unittest.TestCase):
    def test_forward_applies_log(self):
        glucose_signal = np.array([1.0, np.e, np.e ** 2])
        np.testing.assert_allclose(
            LogScalePreprocessor().forward(glucose_signal), [0.0, 1.0, 2.0], atol=1e-10
        )

    def test_inverse_applies_exp(self):
        log_signal = np.array([0.0, 1.0, 2.0])
        np.testing.assert_allclose(
            LogScalePreprocessor().inverse(log_signal), [1.0, np.e, np.e ** 2], atol=1e-10
        )

    def test_roundtrip_recovers_original(self):
        glucose_signal = np.array([80.0, 120.0, 180.0, 250.0])
        preprocessor = LogScalePreprocessor()
        np.testing.assert_allclose(
            preprocessor.inverse(preprocessor.forward(glucose_signal)),
            glucose_signal,
            atol=1e-10,
        )

    def test_zero_value_raises(self):
        with self.assertRaises(ValueError):
            LogScalePreprocessor().forward(np.array([0.0, 120.0, 200.0]))

    def test_negative_value_raises(self):
        with self.assertRaises(ValueError):
            LogScalePreprocessor().forward(np.array([-5.0, 120.0, 200.0]))


if __name__ == "__main__":
    unittest.main()
