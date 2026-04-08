#!/usr/bin/env python3
"""Glucose data filter evaluator."""

import argparse
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ---------------------------------------------------------------------------
# Preprocessors
# ---------------------------------------------------------------------------

class GlucosePreprocessor(ABC):
    @abstractmethod
    def forward(self, glucose_signal: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def inverse(self, transformed_signal: np.ndarray) -> np.ndarray:
        ...

    def __str__(self) -> str:
        return self.__class__.__name__


class IdentityPreprocessor(GlucosePreprocessor):
    def forward(self, glucose_signal: np.ndarray) -> np.ndarray:
        return glucose_signal

    def inverse(self, transformed_signal: np.ndarray) -> np.ndarray:
        return transformed_signal


class LogScalePreprocessor(GlucosePreprocessor):
    def forward(self, glucose_signal: np.ndarray) -> np.ndarray:
        if np.any(glucose_signal <= 0):
            raise ValueError(
                "Log scale requires all glucose values to be strictly positive; "
                f"got min={glucose_signal.min()}"
            )
        return np.log(glucose_signal)

    def inverse(self, transformed_signal: np.ndarray) -> np.ndarray:
        return np.exp(transformed_signal)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

class IdentityFilter:
    """No-op filter — returns the signal unchanged."""
    def apply(self, signal: np.ndarray) -> np.ndarray:
        return signal.copy()

    def __str__(self) -> str:
        return "IdentityFilter"


class GlucoseFilter(ABC):
    def __init__(self, window_pre: int = 5, window_post: int = 5):
        if window_pre < 0 or window_post < 0:
            raise ValueError("window_pre and window_post must be non-negative")
        self.window_pre = window_pre
        self.window_post = window_post

    @property
    def window(self) -> int:
        return self.window_pre + self.window_post + 1

    @abstractmethod
    def apply(self, signal: np.ndarray) -> np.ndarray:
        ...

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(pre={self.window_pre}, post={self.window_post})"


class SavitzkyGolayFilter(GlucoseFilter):
    def __init__(self, window_pre: int = 5, window_post: int = 5, polyorder: int = 3):
        super().__init__(window_pre, window_post)
        if window_pre != window_post:
            raise ValueError(
                f"SavitzkyGolayFilter requires a symmetric window "
                f"(window_pre={window_pre} != window_post={window_post})"
            )
        if self.window <= polyorder:
            raise ValueError(
                f"window ({self.window}) must be greater than polyorder ({polyorder})"
            )
        self.polyorder = polyorder

    def apply(self, signal: np.ndarray) -> np.ndarray:
        return savgol_filter(signal, window_length=self.window, polyorder=self.polyorder)

    def __str__(self) -> str:
        return (
            f"SavitzkyGolayFilter(pre={self.window_pre}, post={self.window_post}, "
            f"polyorder={self.polyorder})"
        )


class MovingAverageFilter(GlucoseFilter):
    def apply(self, signal: np.ndarray) -> np.ndarray:
        num_samples = len(signal)
        smoothed = np.empty(num_samples)
        for sample_idx in range(num_samples):
            window_start = max(0, sample_idx - self.window_pre)
            window_end = min(num_samples, sample_idx + self.window_post + 1)
            smoothed[sample_idx] = signal[window_start:window_end].mean()
        return smoothed


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mean_point_distance(original: np.ndarray, filtered: np.ndarray) -> float:
    return float(np.mean(np.abs(original - filtered)))


def mean_absolute_first_difference(signal: np.ndarray) -> float:
    """Mean absolute step-to-step change of a signal."""
    return float(np.mean(np.abs(np.diff(signal))))


NPTS_THRESHOLD_MG_DL = 25.0  # mg/dL per 5-min sample — above this is non-physiologic


def non_physiologic_transition_score(signal: np.ndarray, threshold: float = NPTS_THRESHOLD_MG_DL) -> float:
    """Sum of per-step excesses above the physiologic rate-of-change threshold."""
    step_sizes = np.abs(np.diff(signal))
    return float(np.sum(np.maximum(0.0, step_sizes - threshold)))


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_data(path: str) -> np.ndarray:
    glucose_df = pd.read_csv(path, parse_dates=["timestamp"])
    return glucose_df["mg/dL"].astype(float).to_numpy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

FILTERS = {
    "savgol": "Savitzky-Golay",
    "ma": "Moving Average",
}

PREPROCESSORS = {
    "none": "No preprocessing",
    "log": "Log scale",
}


def main():
    parser = argparse.ArgumentParser(description="Evaluate glucose data filters.")
    parser.add_argument("csv", help="Path to glucose CSV file")
    parser.add_argument(
        "--filter", "-f", choices=list(FILTERS), default="savgol",
        help="Filter to apply (default: savgol)"
    )
    parser.add_argument(
        "--window-pre", type=int, default=5,
        help="Points before current sample (default: 5)"
    )
    parser.add_argument(
        "--window-post", type=int, default=5,
        help="Points after current sample (default: 5)"
    )
    parser.add_argument(
        "--polyorder", "-p", type=int, default=3,
        help="Polynomial order for Savitzky-Golay (default: 3)"
    )
    parser.add_argument(
        "--preprocessor", choices=list(PREPROCESSORS), default="none",
        help="Preprocessing transform applied before filtering (default: none)"
    )
    args = parser.parse_args()

    if args.filter == "savgol":
        glucose_filter = SavitzkyGolayFilter(args.window_pre, args.window_post, args.polyorder)
    else:
        glucose_filter = MovingAverageFilter(args.window_pre, args.window_post)

    if args.preprocessor == "log":
        preprocessor = LogScalePreprocessor()
    else:
        preprocessor = IdentityPreprocessor()

    glucose_signal = load_data(args.csv)
    transformed_signal = preprocessor.forward(glucose_signal)
    filtered_transformed_signal = glucose_filter.apply(transformed_signal)
    filtered_signal = preprocessor.inverse(filtered_transformed_signal)
    mean_abs_error = mean_point_distance(glucose_signal, filtered_signal)

    print(f"Preprocessor : {preprocessor}")
    print(f"Filter       : {glucose_filter}")
    print(f"Points       : {len(glucose_signal)}")
    print(f"Mean point distance (MAE vs original): {mean_abs_error:.4f} mg/dL")


if __name__ == "__main__":
    main()
