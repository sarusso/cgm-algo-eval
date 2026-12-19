"""The two working modes (smoothing, derivative): their filters and their metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from derivative_filters import DERIVATIVE_FILTERS, DerivativeFilter
from metrics import DERIVATIVE_METRICS, SMOOTHING_METRICS, Metric
from smoothing_filters import SMOOTHING_FILTERS, WindowedFilter


@dataclass(frozen=True)
class Mode:
    identifier: str
    display_name: str
    filters: dict[str, type[WindowedFilter]]
    metrics: list[Metric]


MODES: dict[str, Mode] = {
    "smoothing": Mode(
        identifier="smoothing",
        display_name="Smoothing",
        filters=SMOOTHING_FILTERS,
        metrics=SMOOTHING_METRICS,
    ),
    "derivative": Mode(
        identifier="derivative",
        display_name="Derivative",
        filters=DERIVATIVE_FILTERS,
        metrics=DERIVATIVE_METRICS,
    ),
}


def build_filter(
    filter_class: type[WindowedFilter],
    window_pre: int,
    window_post: int,
    extra_arguments: dict,
    sample_interval_minutes: float,
) -> WindowedFilter:
    """Instantiate any filter of either mode from the same set of arguments."""
    constructor_arguments = dict(extra_arguments)
    if filter_class.takes_window_arguments:
        constructor_arguments["window_pre"] = window_pre
        constructor_arguments["window_post"] = window_post
    if issubclass(filter_class, DerivativeFilter):
        constructor_arguments["sample_interval_minutes"] = sample_interval_minutes
    try:
        return filter_class(**constructor_arguments)
    except TypeError as argument_error:
        raise ValueError(
            f"Invalid arguments for {filter_class.__name__}: {argument_error}"
        ) from argument_error


def apply_filter(glucose_filter: WindowedFilter, glucose_signal: np.ndarray) -> np.ndarray:
    """Run a filter: mg/dL out for a smoothing filter, mg/dL/min out for a derivative filter."""
    if isinstance(glucose_filter, DerivativeFilter):
        return glucose_filter.differentiate(glucose_signal)
    return glucose_filter.smooth(glucose_signal)


def compute_metric_values(
    mode: Mode,
    glucose_signal: np.ndarray,
    filter_output: np.ndarray,
    sample_interval_minutes: float,
) -> dict[str, float]:
    return {
        metric.identifier: metric.compute(glucose_signal, filter_output, sample_interval_minutes)
        for metric in mode.metrics
    }
