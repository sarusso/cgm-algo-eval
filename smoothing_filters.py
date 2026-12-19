"""Smoothing filters: glucose signal in, smoothed glucose signal out (mg/dL)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs


class WindowedFilter(ABC):
    """Common base of all filters: a window of samples around the current one.

    ``window_pre`` samples before the current sample and ``window_post`` samples
    after it are used, so the window holds ``window_pre + window_post + 1`` samples.
    """

    display_name: str = ""
    takes_window_arguments: bool = True
    default_extra_arguments: dict = {}

    def __init__(self, window_pre: int = 5, window_post: int = 5):
        if window_pre < 0 or window_post < 0:
            raise ValueError("window_pre and window_post must be non-negative")
        self.window_pre = window_pre
        self.window_post = window_post

    @property
    def window(self) -> int:
        return self.window_pre + self.window_post + 1

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(pre={self.window_pre}, post={self.window_post})"


class SmoothingFilter(WindowedFilter):
    @abstractmethod
    def smooth(self, glucose_signal: np.ndarray) -> np.ndarray:
        """Return the smoothed glucose signal, in mg/dL, one value per input sample."""


class IdentityFilter(SmoothingFilter):
    """No-op filter: returns the signal unchanged."""

    display_name = "None"
    takes_window_arguments = False

    def __init__(self):
        super().__init__(window_pre=0, window_post=0)

    def smooth(self, glucose_signal: np.ndarray) -> np.ndarray:
        return glucose_signal.copy()

    def __str__(self) -> str:
        return "IdentityFilter"


class MovingAverageFilter(SmoothingFilter):
    """Arithmetic mean over the window; the window shrinks at the edges of the signal."""

    display_name = "Moving Average"

    def smooth(self, glucose_signal: np.ndarray) -> np.ndarray:
        num_samples = len(glucose_signal)
        sample_indexes = np.arange(num_samples)
        window_starts = np.maximum(0, sample_indexes - self.window_pre)
        window_ends = np.minimum(num_samples, sample_indexes + self.window_post + 1)
        cumulative_sum = np.concatenate(([0.0], np.cumsum(glucose_signal, dtype=float)))
        window_sums = cumulative_sum[window_ends] - cumulative_sum[window_starts]
        return window_sums / (window_ends - window_starts)


def validate_polynomial_window(window: int, polyorder: int) -> None:
    if window <= polyorder:
        raise ValueError(f"window ({window}) must be greater than polyorder ({polyorder})")


def fit_local_polynomial(
    signal: np.ndarray,
    window_pre: int,
    window_post: int,
    polyorder: int,
    derivative_order: int = 0,
    sample_spacing: float = 1.0,
) -> np.ndarray:
    """Savitzky-Golay core: least-squares polynomial over the window, evaluated at each sample.

    Returns the value of the fitted polynomial (``derivative_order=0``) or of its
    derivative at the current sample. The window may be asymmetric. Near the edges,
    where the full window is not available, the polynomial is fitted over the first
    (or last) full window and evaluated at the edge samples.
    """
    num_samples = len(signal)
    window_length = window_pre + window_post + 1
    validate_polynomial_window(window_length, polyorder)
    if num_samples < window_length:
        raise ValueError(
            f"signal has {num_samples} samples, fewer than the window ({window_length})"
        )

    def coefficients_at(position_in_window: int) -> np.ndarray:
        return savgol_coeffs(
            window_length,
            polyorder,
            deriv=derivative_order,
            delta=sample_spacing,
            pos=position_in_window,
            use="dot",
        )

    signal = np.asarray(signal, dtype=float)
    fitted = np.empty(num_samples)
    fitted[window_pre:num_samples - window_post] = (
        sliding_window_view(signal, window_length) @ coefficients_at(window_pre)
    )
    first_window = signal[:window_length]
    for sample_idx in range(window_pre):
        fitted[sample_idx] = first_window @ coefficients_at(sample_idx)
    last_window = signal[num_samples - window_length:]
    last_window_start = num_samples - window_length
    for sample_idx in range(num_samples - window_post, num_samples):
        fitted[sample_idx] = last_window @ coefficients_at(sample_idx - last_window_start)
    return fitted


class SavitzkyGolayFilter(SmoothingFilter):
    """Least-squares polynomial fit over the window, evaluated at the current sample."""

    display_name = "Savitzky-Golay"
    default_extra_arguments = {"polyorder": 3}

    def __init__(self, window_pre: int = 5, window_post: int = 5, polyorder: int = 3):
        super().__init__(window_pre, window_post)
        validate_polynomial_window(self.window, polyorder)
        self.polyorder = polyorder

    def smooth(self, glucose_signal: np.ndarray) -> np.ndarray:
        return fit_local_polynomial(
            glucose_signal, self.window_pre, self.window_post, self.polyorder
        )

    def __str__(self) -> str:
        return (
            f"SavitzkyGolayFilter(pre={self.window_pre}, post={self.window_post}, "
            f"polyorder={self.polyorder})"
        )


SMOOTHING_FILTERS: dict[str, type[SmoothingFilter]] = {
    "none": IdentityFilter,
    "savgol": SavitzkyGolayFilter,
    "ma": MovingAverageFilter,
}
