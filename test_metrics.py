"""Unit tests for the evaluation metrics."""

import unittest

import numpy as np

from metrics import (
    DERIVATIVE_METRICS,
    SMOOTHING_METRICS,
    mean_absolute_first_difference,
    mean_point_distance,
    non_physiologic_rate_score,
    non_physiologic_transition_score,
    projection_error,
    rate_roughness,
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


class TestMeanAbsoluteFirstDifference(unittest.TestCase):
    def test_constant_signal_gives_zero(self):
        self.assertAlmostEqual(mean_absolute_first_difference(np.full(10, 120.0)), 0.0)

    def test_known_steps(self):
        # steps: +10, -20, +30 → mean absolute = 20
        glucose_signal = np.array([100.0, 110.0, 90.0, 120.0])
        self.assertAlmostEqual(mean_absolute_first_difference(glucose_signal), 20.0)


class TestNonPhysiologicTransitionScore(unittest.TestCase):
    def test_steps_within_threshold_give_zero(self):
        glucose_signal = np.array([100.0, 120.0, 140.0, 130.0])
        self.assertAlmostEqual(non_physiologic_transition_score(glucose_signal), 0.0)

    def test_excess_above_threshold_is_summed(self):
        # steps: +30 and -45 against a threshold of 25 → excesses 5 and 20
        glucose_signal = np.array([100.0, 130.0, 85.0])
        self.assertAlmostEqual(non_physiologic_transition_score(glucose_signal), 25.0)


class TestRateRoughness(unittest.TestCase):
    def test_constant_rate_gives_zero(self):
        self.assertAlmostEqual(rate_roughness(np.full(10, 1.5)), 0.0)

    def test_known_changes(self):
        # changes: +1, -3 → mean absolute = 2
        rate_of_change = np.array([0.0, 1.0, -2.0])
        self.assertAlmostEqual(rate_roughness(rate_of_change), 2.0)


class TestNonPhysiologicRateScore(unittest.TestCase):
    def test_rates_within_threshold_give_zero(self):
        rate_of_change = np.array([-4.0, 0.0, 3.0, 5.0])
        self.assertAlmostEqual(non_physiologic_rate_score(rate_of_change), 0.0)

    def test_excess_above_threshold_is_summed_for_both_signs(self):
        # excesses above 5 mg/dL/min: 1 and 2.5
        rate_of_change = np.array([6.0, -7.5, 2.0])
        self.assertAlmostEqual(non_physiologic_rate_score(rate_of_change), 3.5)


class TestProjectionError(unittest.TestCase):
    def test_exact_rate_on_linear_signal_gives_zero(self):
        # 2 mg/dL/min sampled every 5 minutes
        glucose_signal = 100.0 + 10.0 * np.arange(20)
        rate_of_change = np.full(20, 2.0)
        self.assertAlmostEqual(
            projection_error(glucose_signal, rate_of_change, sample_interval_minutes=5.0), 0.0
        )

    def test_zero_rate_on_linear_signal_gives_the_missed_change(self):
        # Glucose rises 30 mg/dL in 15 minutes; a zero rate misses all of it
        glucose_signal = 100.0 + 10.0 * np.arange(20)
        rate_of_change = np.zeros(20)
        self.assertAlmostEqual(
            projection_error(glucose_signal, rate_of_change, sample_interval_minutes=5.0), 30.0
        )

    def test_horizon_is_configurable(self):
        glucose_signal = 100.0 + 10.0 * np.arange(20)
        rate_of_change = np.zeros(20)
        self.assertAlmostEqual(
            projection_error(
                glucose_signal, rate_of_change, sample_interval_minutes=5.0, horizon_minutes=30.0
            ),
            60.0,
        )

    def test_signal_shorter_than_horizon_raises(self):
        with self.assertRaises(ValueError):
            projection_error(np.array([100.0, 110.0, 120.0]), np.zeros(3), sample_interval_minutes=5.0)

    def test_horizon_shorter_than_one_sample_raises(self):
        with self.assertRaises(ValueError):
            projection_error(
                np.linspace(100, 200, 20), np.zeros(20),
                sample_interval_minutes=5.0, horizon_minutes=1.0,
            )


class TestMetricLists(unittest.TestCase):
    def test_every_metric_computes_a_number(self):
        glucose_signal = 150.0 + 20.0 * np.sin(np.linspace(0, 6, 50))
        rate_of_change = np.gradient(glucose_signal) / 5.0
        for metric in SMOOTHING_METRICS:
            self.assertIsInstance(metric.compute(glucose_signal, glucose_signal, 5.0), float)
        for metric in DERIVATIVE_METRICS:
            self.assertIsInstance(metric.compute(glucose_signal, rate_of_change, 5.0), float)

    def test_metric_identifiers_are_unique(self):
        for metric_list in (SMOOTHING_METRICS, DERIVATIVE_METRICS):
            identifiers = [metric.identifier for metric in metric_list]
            self.assertEqual(len(identifiers), len(set(identifiers)))


if __name__ == "__main__":
    unittest.main()
