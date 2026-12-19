"""Unit tests for the command line module."""

import csv
import os
import tempfile
import unittest

import numpy as np

from evaluate import load_data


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


if __name__ == "__main__":
    unittest.main()
