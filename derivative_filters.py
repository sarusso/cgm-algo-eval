"""Derivative filters: glucose signal in, rate of change out (mg/dL/min)."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from smoothing_filters import (
    MovingAverageFilter,
    SavitzkyGolayFilter,
    SmoothingFilter,
    WindowedFilter,
    fit_local_polynomial,
    validate_polynomial_window,
)

DEFAULT_SAMPLE_INTERVAL_MINUTES = 5.0


class DerivativeFilter(WindowedFilter):
    """Estimates the rate of change of an evenly sampled glucose signal."""

    def __init__(
        self,
        window_pre: int = 5,
        window_post: int = 5,
        sample_interval_minutes: float = DEFAULT_SAMPLE_INTERVAL_MINUTES,
    ):
        super().__init__(window_pre, window_post)
        if sample_interval_minutes <= 0:
            raise ValueError("sample_interval_minutes must be positive")
        self.sample_interval_minutes = sample_interval_minutes

    @abstractmethod
    def differentiate(self, glucose_signal: np.ndarray) -> np.ndarray:
        """Return the rate of change, in mg/dL/min, one value per input sample."""


def backward_difference(signal: np.ndarray, sample_interval_minutes: float) -> np.ndarray:
    """Change from the previous sample to the current one, per minute.

    The first sample has no predecessor, so it takes the value of the second.
    """
    if len(signal) < 2:
        raise ValueError("at least two samples are needed to compute a difference")
    rate_of_change = np.diff(np.asarray(signal, dtype=float)) / sample_interval_minutes
    return np.concatenate(([rate_of_change[0]], rate_of_change))


class RawDifferenceFilter(DerivativeFilter):
    """Backward difference of the unsmoothed signal: the noisy baseline."""

    display_name = "Raw difference"
    takes_window_arguments = False

    def __init__(self, sample_interval_minutes: float = DEFAULT_SAMPLE_INTERVAL_MINUTES):
        super().__init__(
            window_pre=0, window_post=0, sample_interval_minutes=sample_interval_minutes
        )

    def differentiate(self, glucose_signal: np.ndarray) -> np.ndarray:
        return backward_difference(glucose_signal, self.sample_interval_minutes)

    def __str__(self) -> str:
        return "RawDifferenceFilter"


class SmoothedDifferenceFilter(DerivativeFilter):
    """Smooths the signal with a smoothing filter, then takes the backward difference.

    Subclasses only set ``smoothing_filter_class``. The window and any extra
    arguments are those of the smoothing filter; the backward difference reaches
    one further sample into the past.
    """

    smoothing_filter_class: type[SmoothingFilter]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.display_name = f"{cls.smoothing_filter_class.display_name} + difference"
        cls.default_extra_arguments = dict(cls.smoothing_filter_class.default_extra_arguments)

    def __init__(
        self,
        window_pre: int = 5,
        window_post: int = 5,
        sample_interval_minutes: float = DEFAULT_SAMPLE_INTERVAL_MINUTES,
        **smoothing_arguments,
    ):
        super().__init__(window_pre, window_post, sample_interval_minutes)
        self.smoothing_filter = self.smoothing_filter_class(
            window_pre, window_post, **smoothing_arguments
        )

    def differentiate(self, glucose_signal: np.ndarray) -> np.ndarray:
        smoothed_signal = self.smoothing_filter.smooth(glucose_signal)
        return backward_difference(smoothed_signal, self.sample_interval_minutes)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.smoothing_filter})"


class MovingAverageDifferenceFilter(SmoothedDifferenceFilter):
    smoothing_filter_class = MovingAverageFilter


class SavitzkyGolayDifferenceFilter(SmoothedDifferenceFilter):
    smoothing_filter_class = SavitzkyGolayFilter


class SavitzkyGolayDerivativeFilter(DerivativeFilter):
    """Slope, at the current sample, of the least-squares polynomial fitted over the window.

    With ``polyorder=1`` this is the slope of the regression line through the window.
    """

    display_name = "Savitzky-Golay derivative"
    default_extra_arguments = {"polyorder": 3}

    def __init__(
        self,
        window_pre: int = 5,
        window_post: int = 5,
        sample_interval_minutes: float = DEFAULT_SAMPLE_INTERVAL_MINUTES,
        polyorder: int = 3,
    ):
        super().__init__(window_pre, window_post, sample_interval_minutes)
        if polyorder < 1:
            raise ValueError("polyorder must be at least 1 to compute a derivative")
        validate_polynomial_window(self.window, polyorder)
        self.polyorder = polyorder

    def differentiate(self, glucose_signal: np.ndarray) -> np.ndarray:
        return fit_local_polynomial(
            glucose_signal,
            self.window_pre,
            self.window_post,
            self.polyorder,
            derivative_order=1,
            sample_spacing=self.sample_interval_minutes,
        )

    def __str__(self) -> str:
        return (
            f"SavitzkyGolayDerivativeFilter(pre={self.window_pre}, post={self.window_post}, "
            f"polyorder={self.polyorder})"
        )


DERIVATIVE_FILTERS: dict[str, type[DerivativeFilter]] = {
    "raw": RawDifferenceFilter,
    "ma_difference": MovingAverageDifferenceFilter,
    "savgol_difference": SavitzkyGolayDifferenceFilter,
    "savgol_derivative": SavitzkyGolayDerivativeFilter,
}
