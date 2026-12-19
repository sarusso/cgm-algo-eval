"""Unit tests for the derivative filters and for building filters by mode."""

import unittest

import numpy as np

from derivative_filters import (
    DERIVATIVE_FILTERS,
    MovingAverageDifferenceFilter,
    RawDifferenceFilter,
    SavitzkyGolayDerivativeFilter,
    SavitzkyGolayDifferenceFilter,
    SmoothedDifferenceFilter,
    backward_difference,
)
from modes import MODES, apply_filter, build_filter
from smoothing_filters import MovingAverageFilter, SavitzkyGolayFilter

SAMPLE_INTERVAL_MINUTES = 5.0


def linear_glucose_signal(rate_mg_dl_per_min: float, num_samples: int = 60) -> np.ndarray:
    return 100.0 + rate_mg_dl_per_min * SAMPLE_INTERVAL_MINUTES * np.arange(num_samples)


def noisy_sine_glucose_signal() -> tuple[np.ndarray, np.ndarray]:
    """A noisy glucose signal and the true rate of change of its clean version."""
    minutes = SAMPLE_INTERVAL_MINUTES * np.arange(400)
    angular_frequency = 2 * np.pi / 240.0
    clean_signal = 150.0 + 50.0 * np.sin(angular_frequency * minutes)
    true_rate_of_change = 50.0 * angular_frequency * np.cos(angular_frequency * minutes)
    rng = np.random.default_rng(seed=0)
    noisy_signal = clean_signal + rng.normal(scale=3.0, size=clean_signal.shape)
    return noisy_signal, true_rate_of_change


class TestBackwardDifference(unittest.TestCase):
    def test_known_values_per_minute(self):
        signal = np.array([100.0, 110.0, 105.0])
        np.testing.assert_allclose(
            backward_difference(signal, sample_interval_minutes=5.0), [2.0, 2.0, -1.0]
        )

    def test_fewer_than_two_samples_raises(self):
        with self.assertRaises(ValueError):
            backward_difference(np.array([100.0]), sample_interval_minutes=5.0)


class TestDerivativeFilterValidation(unittest.TestCase):
    def test_non_positive_sample_interval_raises(self):
        with self.assertRaises(ValueError):
            RawDifferenceFilter(sample_interval_minutes=0.0)

    def test_negative_window_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayDerivativeFilter(window_pre=-1, window_post=5)

    def test_window_not_greater_than_polyorder_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayDerivativeFilter(window_pre=1, window_post=1, polyorder=5)

    def test_polyorder_zero_raises(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayDerivativeFilter(window_pre=3, window_post=3, polyorder=0)


class TestAllDerivativeFilters(unittest.TestCase):
    """Properties every derivative filter must have."""

    def build_every_filter(self):
        return [
            build_filter(
                filter_class, 4, 4, dict(filter_class.default_extra_arguments),
                SAMPLE_INTERVAL_MINUTES,
            )
            for filter_class in DERIVATIVE_FILTERS.values()
        ]

    def test_output_shape_matches_input(self):
        glucose_signal = linear_glucose_signal(1.0)
        for derivative_filter in self.build_every_filter():
            with self.subTest(derivative_filter=str(derivative_filter)):
                rate_of_change = derivative_filter.differentiate(glucose_signal)
                self.assertEqual(rate_of_change.shape, glucose_signal.shape)

    def test_constant_signal_gives_zero_rate(self):
        glucose_signal = np.full(60, 140.0)
        for derivative_filter in self.build_every_filter():
            with self.subTest(derivative_filter=str(derivative_filter)):
                np.testing.assert_allclose(
                    derivative_filter.differentiate(glucose_signal), 0.0, atol=1e-8
                )

    def test_linear_signal_gives_its_slope_away_from_the_edges(self):
        # 1.5 mg/dL/min; the moving average shrinks its window at the edges, so skip them
        glucose_signal = linear_glucose_signal(1.5)
        for derivative_filter in self.build_every_filter():
            with self.subTest(derivative_filter=str(derivative_filter)):
                rate_of_change = derivative_filter.differentiate(glucose_signal)
                np.testing.assert_allclose(rate_of_change[6:-6], 1.5, atol=1e-7)

    def test_rate_scales_with_sample_interval(self):
        glucose_signal = linear_glucose_signal(1.0)
        for filter_class in DERIVATIVE_FILTERS.values():
            with self.subTest(filter_class=filter_class.__name__):
                extra_arguments = dict(filter_class.default_extra_arguments)
                rate_at_five_minutes = build_filter(
                    filter_class, 4, 4, extra_arguments, 5.0
                ).differentiate(glucose_signal)
                rate_at_one_minute = build_filter(
                    filter_class, 4, 4, extra_arguments, 1.0
                ).differentiate(glucose_signal)
                np.testing.assert_allclose(rate_at_one_minute, rate_at_five_minutes * 5.0, atol=1e-7)


class TestRawDifferenceFilter(unittest.TestCase):
    def test_equals_backward_difference(self):
        glucose_signal = np.array([100.0, 110.0, 105.0, 125.0])
        np.testing.assert_allclose(
            RawDifferenceFilter().differentiate(glucose_signal), [2.0, 2.0, -1.0, 4.0]
        )


class TestSmoothedDifferenceFilter(unittest.TestCase):
    def test_subclass_only_sets_the_smoothing_filter(self):
        self.assertIs(MovingAverageDifferenceFilter.smoothing_filter_class, MovingAverageFilter)
        self.assertEqual(MovingAverageDifferenceFilter.display_name, "Moving Average + difference")
        self.assertEqual(
            SavitzkyGolayDifferenceFilter.default_extra_arguments,
            SavitzkyGolayFilter.default_extra_arguments,
        )

    def test_new_subclass_works_without_further_code(self):
        class TrailingAverageDifferenceFilter(SmoothedDifferenceFilter):
            smoothing_filter_class = MovingAverageFilter

        derivative_filter = TrailingAverageDifferenceFilter(window_pre=3, window_post=0)
        rate_of_change = derivative_filter.differentiate(linear_glucose_signal(2.0))
        np.testing.assert_allclose(rate_of_change[5:], 2.0, atol=1e-8)

    def test_equals_difference_of_the_smoothed_signal(self):
        glucose_signal, _ = noisy_sine_glucose_signal()
        derivative_filter = SavitzkyGolayDifferenceFilter(window_pre=4, window_post=2, polyorder=2)
        smoothed_signal = SavitzkyGolayFilter(window_pre=4, window_post=2, polyorder=2).smooth(glucose_signal)
        np.testing.assert_allclose(
            derivative_filter.differentiate(glucose_signal),
            backward_difference(smoothed_signal, SAMPLE_INTERVAL_MINUTES),
            atol=1e-10,
        )

    def test_smoothing_arguments_reach_the_smoothing_filter(self):
        derivative_filter = SavitzkyGolayDifferenceFilter(window_pre=4, window_post=4, polyorder=2)
        self.assertEqual(derivative_filter.smoothing_filter.polyorder, 2)
        self.assertEqual(derivative_filter.smoothing_filter.window, 9)

    def test_invalid_smoothing_arguments_raise(self):
        with self.assertRaises(ValueError):
            SavitzkyGolayDifferenceFilter(window_pre=1, window_post=1, polyorder=5)

    def test_closer_to_true_rate_than_raw_difference(self):
        glucose_signal, true_rate_of_change = noisy_sine_glucose_signal()
        raw_error = np.std(RawDifferenceFilter().differentiate(glucose_signal) - true_rate_of_change)
        smoothed_error = np.std(
            MovingAverageDifferenceFilter(window_pre=3, window_post=3).differentiate(glucose_signal)
            - true_rate_of_change
        )
        self.assertLess(smoothed_error, raw_error)


class TestSavitzkyGolayDerivativeFilter(unittest.TestCase):
    def test_quadratic_signal_gives_exact_derivative(self):
        minutes = SAMPLE_INTERVAL_MINUTES * np.arange(60)
        glucose_signal = 100.0 + 0.8 * minutes - 0.002 * minutes ** 2
        true_rate_of_change = 0.8 - 0.004 * minutes
        derivative_filter = SavitzkyGolayDerivativeFilter(window_pre=5, window_post=5, polyorder=2)
        np.testing.assert_allclose(
            derivative_filter.differentiate(glucose_signal), true_rate_of_change, atol=1e-7
        )

    def test_trailing_window_gives_exact_derivative_of_quadratic(self):
        minutes = SAMPLE_INTERVAL_MINUTES * np.arange(60)
        glucose_signal = 100.0 + 0.8 * minutes - 0.002 * minutes ** 2
        true_rate_of_change = 0.8 - 0.004 * minutes
        derivative_filter = SavitzkyGolayDerivativeFilter(window_pre=6, window_post=0, polyorder=2)
        np.testing.assert_allclose(
            derivative_filter.differentiate(glucose_signal), true_rate_of_change, atol=1e-7
        )

    def test_polyorder_one_is_the_regression_slope(self):
        rng = np.random.default_rng(seed=3)
        glucose_signal = 150 + np.cumsum(rng.normal(scale=3, size=40))
        derivative_filter = SavitzkyGolayDerivativeFilter(window_pre=5, window_post=0, polyorder=1)
        rate_of_change = derivative_filter.differentiate(glucose_signal)
        window_minutes = SAMPLE_INTERVAL_MINUTES * np.arange(6)
        regression_slope = np.polyfit(window_minutes, glucose_signal[15:21], deg=1)[0]
        self.assertAlmostEqual(rate_of_change[20], regression_slope, places=8)

    def test_trailing_window_ignores_later_samples(self):
        rng = np.random.default_rng(seed=4)
        glucose_signal = 150 + np.cumsum(rng.normal(scale=3, size=80))
        altered_signal = glucose_signal.copy()
        altered_signal[50:] += 40.0
        derivative_filter = SavitzkyGolayDerivativeFilter(window_pre=6, window_post=0, polyorder=2)
        np.testing.assert_allclose(
            derivative_filter.differentiate(glucose_signal)[10:50],
            derivative_filter.differentiate(altered_signal)[10:50],
            atol=1e-8,
        )

    def test_closer_to_true_rate_than_raw_difference(self):
        glucose_signal, true_rate_of_change = noisy_sine_glucose_signal()
        raw_error = np.std(RawDifferenceFilter().differentiate(glucose_signal) - true_rate_of_change)
        filtered_error = np.std(
            SavitzkyGolayDerivativeFilter(window_pre=5, window_post=5).differentiate(glucose_signal)
            - true_rate_of_change
        )
        self.assertLess(filtered_error, raw_error)


class TestModes(unittest.TestCase):
    def test_every_filter_of_every_mode_builds_and_runs(self):
        glucose_signal, _ = noisy_sine_glucose_signal()
        for mode in MODES.values():
            for filter_key, filter_class in mode.filters.items():
                with self.subTest(mode=mode.identifier, filter_key=filter_key):
                    glucose_filter = build_filter(
                        filter_class, 4, 4, dict(filter_class.default_extra_arguments),
                        SAMPLE_INTERVAL_MINUTES,
                    )
                    filter_output = apply_filter(glucose_filter, glucose_signal)
                    self.assertEqual(filter_output.shape, glucose_signal.shape)
                    self.assertTrue(filter_class.display_name)

    def test_filter_keys_do_not_overlap_between_modes(self):
        smoothing_keys = set(MODES["smoothing"].filters)
        derivative_keys = set(MODES["derivative"].filters)
        self.assertFalse(smoothing_keys & derivative_keys)

    def test_unknown_extra_argument_raises_value_error(self):
        with self.assertRaises(ValueError):
            build_filter(MovingAverageFilter, 4, 4, {"polyorder": 3}, SAMPLE_INTERVAL_MINUTES)


if __name__ == "__main__":
    unittest.main()
