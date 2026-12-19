"""Evaluation metrics for smoothing filters and derivative filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Largest physiologically plausible glucose change: 25 mg/dL per 5-minute sample.
NON_PHYSIOLOGIC_STEP_THRESHOLD_MG_DL = 25.0
NON_PHYSIOLOGIC_RATE_THRESHOLD_MG_DL_PER_MIN = 5.0

PROJECTION_HORIZON_MINUTES = 15.0


# ---------------------------------------------------------------------------
# Smoothing metrics
# ---------------------------------------------------------------------------

def mean_point_distance(original: np.ndarray, filtered: np.ndarray) -> float:
    return float(np.mean(np.abs(original - filtered)))


def mean_absolute_first_difference(signal: np.ndarray) -> float:
    """Mean absolute step-to-step change of a signal."""
    return float(np.mean(np.abs(np.diff(signal))))


def non_physiologic_transition_score(
    signal: np.ndarray, threshold: float = NON_PHYSIOLOGIC_STEP_THRESHOLD_MG_DL
) -> float:
    """Sum of per-step excesses above the physiologic step threshold."""
    step_sizes = np.abs(np.diff(signal))
    return float(np.sum(np.maximum(0.0, step_sizes - threshold)))


# ---------------------------------------------------------------------------
# Derivative metrics
# ---------------------------------------------------------------------------

def rate_roughness(rate_of_change: np.ndarray) -> float:
    """Mean absolute change of the rate of change from one sample to the next."""
    return float(np.mean(np.abs(np.diff(rate_of_change))))


def non_physiologic_rate_score(
    rate_of_change: np.ndarray,
    threshold: float = NON_PHYSIOLOGIC_RATE_THRESHOLD_MG_DL_PER_MIN,
) -> float:
    """Sum of the excesses of the absolute rate of change above the physiologic threshold."""
    return float(np.sum(np.maximum(0.0, np.abs(rate_of_change) - threshold)))


def projection_error(
    glucose_signal: np.ndarray,
    rate_of_change: np.ndarray,
    sample_interval_minutes: float,
    horizon_minutes: float = PROJECTION_HORIZON_MINUTES,
) -> float:
    """Mean absolute error of projecting glucose ahead along the rate of change.

    Each sample is projected as ``glucose + rate_of_change * horizon_minutes`` and
    compared with the glucose actually measured ``horizon_minutes`` later.
    """
    horizon_samples = int(round(horizon_minutes / sample_interval_minutes))
    if horizon_samples < 1:
        raise ValueError("the projection horizon must span at least one sample")
    if len(glucose_signal) <= horizon_samples:
        raise ValueError("the signal is shorter than the projection horizon")
    projected_glucose = (
        glucose_signal[:-horizon_samples] + rate_of_change[:-horizon_samples] * horizon_minutes
    )
    return float(np.mean(np.abs(projected_glucose - glucose_signal[horizon_samples:])))


# ---------------------------------------------------------------------------
# Metric lists
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Metric:
    """A metric as shown to the user.

    ``compute`` takes the original glucose signal, the filter output and the
    sample interval in minutes.
    """

    identifier: str
    label: str
    unit: str
    description: str
    decimals: int
    compute: Callable[[np.ndarray, np.ndarray, float], float]


SMOOTHING_METRICS: list[Metric] = [
    Metric(
        identifier="mae",
        label="MAE",
        unit="mg/dL",
        description=(
            "Mean absolute error — point-by-point average distance between "
            "original and filtered signal"
        ),
        decimals=4,
        compute=lambda glucose_signal, smoothed_signal, sample_interval_minutes:
            mean_point_distance(glucose_signal, smoothed_signal),
    ),
    Metric(
        identifier="mafd",
        label="MAFD",
        unit="mg/dL",
        description=(
            "Mean absolute first difference — average step-to-step change of "
            "the filtered signal (roughness)"
        ),
        decimals=4,
        compute=lambda glucose_signal, smoothed_signal, sample_interval_minutes:
            mean_absolute_first_difference(smoothed_signal),
    ),
    Metric(
        identifier="npts",
        label="NPTS",
        unit="mg/dL",
        description=(
            "Non-physiologic transition score — total excess above "
            f"{NON_PHYSIOLOGIC_STEP_THRESHOLD_MG_DL:.0f} mg/dL per 5-min step"
        ),
        decimals=1,
        compute=lambda glucose_signal, smoothed_signal, sample_interval_minutes:
            non_physiologic_transition_score(smoothed_signal),
    ),
]

DERIVATIVE_METRICS: list[Metric] = [
    Metric(
        identifier="rate_roughness",
        label="Rate roughness",
        unit="mg/dL/min",
        description=(
            "Average change of the rate of change from one sample to the next "
            "— high means a jittery trend"
        ),
        decimals=4,
        compute=lambda glucose_signal, rate_of_change, sample_interval_minutes:
            rate_roughness(rate_of_change),
    ),
    Metric(
        identifier="non_physiologic_rate",
        label="Non-physiologic rate",
        unit="mg/dL/min",
        description=(
            "Non-physiologic rate score — total excess of the absolute rate of change above "
            f"{NON_PHYSIOLOGIC_RATE_THRESHOLD_MG_DL_PER_MIN:.0f} mg/dL/min"
        ),
        decimals=2,
        compute=lambda glucose_signal, rate_of_change, sample_interval_minutes:
            non_physiologic_rate_score(rate_of_change),
    ),
    Metric(
        identifier="projection_error",
        label=f"Projection error ({PROJECTION_HORIZON_MINUTES:.0f} min)",
        unit="mg/dL",
        description=(
            "Mean absolute error of glucose projected "
            f"{PROJECTION_HORIZON_MINUTES:.0f} minutes ahead along the rate of change, "
            "against the glucose measured then"
        ),
        decimals=4,
        compute=lambda glucose_signal, rate_of_change, sample_interval_minutes:
            projection_error(glucose_signal, rate_of_change, sample_interval_minutes),
    ),
]
