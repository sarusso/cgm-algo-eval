#!/usr/bin/env python3
"""Command line: apply a smoothing or derivative filter to glucose data and print its metrics."""

import argparse

import numpy as np
import pandas as pd

from derivative_filters import DEFAULT_SAMPLE_INTERVAL_MINUTES
from modes import MODES, apply_filter, build_filter, compute_metric_values

DEFAULT_FILTER_KEYS = {
    "smoothing": "savgol",
    "derivative": "savgol_derivative",
}


def load_data(path: str) -> np.ndarray:
    glucose_df = pd.read_csv(path, parse_dates=["timestamp"])
    return glucose_df["mg/dL"].astype(float).to_numpy()


def main():
    all_filter_keys = [filter_key for mode in MODES.values() for filter_key in mode.filters]

    parser = argparse.ArgumentParser(description="Evaluate glucose data filters.")
    parser.add_argument("csv", help="Path to glucose CSV file")
    parser.add_argument(
        "--mode", "-m", choices=list(MODES), default="smoothing",
        help="Kind of filter to evaluate (default: smoothing)"
    )
    parser.add_argument(
        "--filter", "-f", choices=all_filter_keys, default=None,
        help="Filter to apply; must belong to the chosen mode "
             "(default: savgol for smoothing, savgol_derivative for derivative)"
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
        help="Polynomial order for the Savitzky-Golay filters (default: 3)"
    )
    parser.add_argument(
        "--sample-interval-minutes", type=float, default=DEFAULT_SAMPLE_INTERVAL_MINUTES,
        help=f"Minutes between samples (default: {DEFAULT_SAMPLE_INTERVAL_MINUTES:g})"
    )
    args = parser.parse_args()

    mode = MODES[args.mode]
    filter_key = args.filter or DEFAULT_FILTER_KEYS[mode.identifier]
    if filter_key not in mode.filters:
        parser.error(
            f"filter {filter_key!r} is not a {mode.identifier} filter "
            f"(choose from {', '.join(mode.filters)})"
        )
    filter_class = mode.filters[filter_key]

    extra_arguments = {}
    if "polyorder" in filter_class.default_extra_arguments:
        extra_arguments["polyorder"] = args.polyorder

    glucose_filter = build_filter(
        filter_class, args.window_pre, args.window_post, extra_arguments,
        args.sample_interval_minutes,
    )
    glucose_signal = load_data(args.csv)
    filter_output = apply_filter(glucose_filter, glucose_signal)
    metric_values = compute_metric_values(
        mode, glucose_signal, filter_output, args.sample_interval_minutes
    )

    print(f"Mode   : {mode.display_name}")
    print(f"Filter : {glucose_filter}")
    print(f"Points : {len(glucose_signal)}")
    for metric in mode.metrics:
        metric_value = metric_values[metric.identifier]
        print(f"{metric.label}: {metric_value:.{metric.decimals}f} {metric.unit}")


if __name__ == "__main__":
    main()
