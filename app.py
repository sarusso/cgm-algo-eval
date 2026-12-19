"""Flask web app for interactive evaluation of glucose smoothing and derivative filters."""

from __future__ import annotations

import colorsys
import glob
import hashlib
import importlib.resources
import json
import os
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import timeseria
from flask import Flask, abort, redirect, render_template, request, send_from_directory
from timeseria.datastructures import DataTimePoint, TimeSeries

from derivative_filters import (
    DEFAULT_SAMPLE_INTERVAL_MINUTES,
    SmoothedDifferenceFilter,
    backward_difference,
)
from modes import MODES, Mode, apply_filter, build_filter, compute_metric_values

app = Flask(__name__)

TIMESERIA_STATIC = str(importlib.resources.files(timeseria) / "static")

DATA_DIR = "data"

DATETIME_FORMAT = "%Y-%m-%d %H:%M"

DEFAULT_WINDOW_PRE = 5
DEFAULT_WINDOW_POST = 5

REFERENCE_SERIES_COLOR = "rgb(195,195,205)"
PRIMARY_SERIES_COLOR = "rgb(0,128,128)"
SECONDARY_SERIES_COLOR = "rgb(148,103,189)"


@app.route("/timeseria-static/js/<path:filename>")
def timeseria_js(filename):
    return send_from_directory(TIMESERIA_STATIC + "/js", filename)


@app.route("/timeseria-static/css/<path:filename>")
def timeseria_css(filename):
    return send_from_directory(TIMESERIA_STATIC + "/css", filename)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def available_data_sources() -> list[str]:
    csv_paths = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in '{DATA_DIR}/'")
    return sorted(os.path.splitext(os.path.basename(path))[0] for path in csv_paths)


def load_glucose_dataframe(source_name: str) -> pd.DataFrame:
    csv_path = os.path.join(DATA_DIR, f"{source_name}.csv")
    glucose_df = pd.read_csv(csv_path)
    glucose_df = glucose_df[["timestamp", "mg/dL"]].dropna()
    # Parse manually to handle mixed UTC offsets, then normalise to naive UTC
    glucose_df["timestamp"] = pd.to_datetime(glucose_df["timestamp"], utc=True).dt.tz_localize(None)
    glucose_df = glucose_df.sort_values("timestamp").reset_index(drop=True)
    return glucose_df


def filter_by_time_range(
    glucose_df: pd.DataFrame,
    from_dt: pd.Timestamp | None,
    to_dt: pd.Timestamp | None,
) -> pd.DataFrame:
    if from_dt is not None:
        glucose_df = glucose_df[glucose_df["timestamp"] >= from_dt]
    if to_dt is not None:
        glucose_df = glucose_df[glucose_df["timestamp"] <= to_dt]
    return glucose_df.reset_index(drop=True)


def infer_sample_interval_minutes(glucose_df: pd.DataFrame) -> float:
    """Median spacing between consecutive samples, in minutes."""
    if len(glucose_df) < 2:
        return DEFAULT_SAMPLE_INTERVAL_MINUTES
    median_spacing = glucose_df["timestamp"].diff().median()
    return median_spacing.total_seconds() / 60.0


def parse_datetime(raw: str) -> pd.Timestamp | None:
    raw = raw.strip()
    if not raw:
        return None
    return pd.Timestamp(raw)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def build_timeseries(glucose_df: pd.DataFrame, series_by_label: dict[str, np.ndarray]) -> TimeSeries:
    """One time series with a data label per entry of ``series_by_label``."""
    points = [
        DataTimePoint(
            t=int(timestamp.timestamp()),
            data={
                series_label: float(series_values[sample_idx])
                for series_label, series_values in series_by_label.items()
            },
        )
        for sample_idx, timestamp in enumerate(glucose_df["timestamp"])
    ]
    return TimeSeries(*points)


# drawCallback fires on every redraw (including range selector), unlike
# zoomCallback which only fires for drag-zoom on the main chart. It keeps the
# zoom date pickers and any other plot on the page on the same time range.
_DRAW_CALLBACK_ANCHOR = "animatedZooms: true,"
_DRAW_CALLBACK_SNIPPET = (
    "animatedZooms: true,\n"
    "drawCallback: function(g, is_initial) { onPlotDrawn(g, is_initial); },"
)

# dateWindow sets the initial x-axis zoom in Dygraphs.
# Injected before the always-present drawGrid option.
_DATE_WINDOW_ANCHOR = "drawGrid: true,"

_JS_HELPERS = """
<script>
function updateDatePickersFromZoom(minDateMs, maxDateMs) {
    function msToUTCString(ms) {
        var d = new Date(ms);
        var pad = function(n) { return String(n).padStart(2, '0'); };
        return d.getUTCFullYear() + '-' + pad(d.getUTCMonth()+1) + '-' + pad(d.getUTCDate())
             + ' ' + pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes());
    }
    var fromPicker = document.getElementById('zoom_from_dt')._flatpickr;
    var toPicker   = document.getElementById('zoom_to_dt')._flatpickr;
    if (fromPicker) fromPicker.setDate(msToUTCString(minDateMs), false);
    if (toPicker)   toPicker.setDate(msToUTCString(maxDateMs),   false);
}

window.plotsOnPage = window.plotsOnPage || [];

function onPlotDrawn(drawnPlot, isInitial) {
    if (window.plotsOnPage.indexOf(drawnPlot) < 0) window.plotsOnPage.push(drawnPlot);
    if (isInitial) return;
    var timeRange = drawnPlot.xAxisRange();
    updateDatePickersFromZoom(timeRange[0], timeRange[1]);
    window.plotsOnPage.forEach(function (otherPlot) {
        if (otherPlot === drawnPlot) return;
        var otherTimeRange = otherPlot.xAxisRange();
        if (otherTimeRange[0] !== timeRange[0] || otherTimeRange[1] !== timeRange[1]) {
            otherPlot.updateOptions({dateWindow: timeRange});
        }
    });
}
</script>
"""


def patch_plot_html(plot_html: str, zoom_window_ms: tuple[int, int] | None) -> str:
    """Inject the drawCallback that syncs the zoom pickers and the other plots.

    ``zoom_window_ms`` is the time range the plot opens zoomed on; None shows all the data.
    """
    if _DRAW_CALLBACK_ANCHOR not in plot_html:
        return plot_html
    patched = plot_html.replace(_DRAW_CALLBACK_ANCHOR, _DRAW_CALLBACK_SNIPPET, 1)
    if zoom_window_ms is not None:
        zoom_from_ms, zoom_to_ms = zoom_window_ms
        patched = patched.replace(
            _DATE_WINDOW_ANCHOR,
            f"dateWindow: [{zoom_from_ms}, {zoom_to_ms}],\n{_DATE_WINDOW_ANCHOR}",
            1,
        )
    return _JS_HELPERS + patched


def render_plot(
    glucose_df: pd.DataFrame,
    series_by_label: dict[str, np.ndarray],
    series_colors: dict[str, str],
    zoom_window_ms: tuple[int, int] | None,
) -> str:
    timeseries = build_timeseries(glucose_df, series_by_label)
    return patch_plot_html(
        timeseries.plot(html=True, data_label_colors=series_colors), zoom_window_ms
    )


def build_smoothing_plots(
    glucose_df: pd.DataFrame,
    glucose_signal: np.ndarray,
    smoothed_signal: np.ndarray | None,
    zoom_window_ms: tuple[int, int] | None,
) -> list[dict]:
    series_by_label = {"original": glucose_signal}
    if smoothed_signal is not None:
        series_by_label["filtered"] = smoothed_signal
    series_colors = {"original": PRIMARY_SERIES_COLOR, "filtered": SECONDARY_SERIES_COLOR}
    return [{
        "title": "Glucose (mg/dL)",
        "html": render_plot(glucose_df, series_by_label, series_colors, zoom_window_ms),
    }]


def build_derivative_plots(
    glucose_df: pd.DataFrame,
    glucose_signal: np.ndarray,
    smoothed_signal: np.ndarray | None,
    rate_of_change: np.ndarray,
    raw_rate_of_change: np.ndarray | None,
    zoom_window_ms: tuple[int, int] | None,
) -> list[dict]:
    glucose_series = {"glucose": glucose_signal}
    if smoothed_signal is not None:
        glucose_series["smoothed"] = smoothed_signal
    glucose_colors = {"glucose": PRIMARY_SERIES_COLOR, "smoothed": SECONDARY_SERIES_COLOR}

    # The raw difference goes first so that the filtered rate is drawn on top of it
    rate_series = {}
    if raw_rate_of_change is not None:
        rate_series["raw_difference"] = raw_rate_of_change
    rate_series["rate_of_change"] = rate_of_change
    rate_colors = {"raw_difference": REFERENCE_SERIES_COLOR, "rate_of_change": SECONDARY_SERIES_COLOR}

    return [
        {
            "title": "Glucose (mg/dL)",
            "html": render_plot(glucose_df, glucose_series, glucose_colors, zoom_window_ms),
        },
        {
            "title": "Rate of change (mg/dL/min)",
            "html": render_plot(glucose_df, rate_series, rate_colors, zoom_window_ms),
        },
    ]


# ---------------------------------------------------------------------------
# Shared page state
# ---------------------------------------------------------------------------

def resolve_mode(mode_name: str) -> Mode:
    if mode_name not in MODES:
        abort(404)
    return MODES[mode_name]


def submitted_values():
    """The submitted form on POST, the query string on GET.

    A form posts to the current address, which still carries the query string of
    the mode or tab link that led to the page: the form must win over it.
    """
    return request.form if request.method == "POST" else request.args


def resolve_zoom_range(
    selected_glucose_df: pd.DataFrame, zoom_from_str: str, zoom_to_str: str
) -> tuple[pd.Timestamp, pd.Timestamp, tuple[int, int] | None]:
    """Zoom range kept within the loaded data, and the plot window it corresponds to.

    A missing, empty or out-of-range zoom falls back to all the loaded data, for
    which the plot window is None.
    """
    loaded_from = selected_glucose_df["timestamp"].min().floor("min")
    loaded_to = selected_glucose_df["timestamp"].max().floor("min")
    zoom_from = parse_datetime(zoom_from_str) or loaded_from
    zoom_to = parse_datetime(zoom_to_str) or loaded_to
    zoom_from = min(max(zoom_from, loaded_from), loaded_to)
    zoom_to = min(max(zoom_to, loaded_from), loaded_to)
    if zoom_from >= zoom_to or (zoom_from == loaded_from and zoom_to == loaded_to):
        return loaded_from, loaded_to, None
    zoom_window_ms = (int(zoom_from.timestamp() * 1000), int(zoom_to.timestamp() * 1000))
    return zoom_from, zoom_to, zoom_window_ms


def load_page_state() -> dict:
    """Dataset, loaded time range and zoom range, common to every page.

    From/To select the data that is loaded, filtered and measured. The zoom range
    only selects the part of it the plots show. The values come from the submitted
    form or, when following a mode or tab link, from the query string.
    """
    data_sources = available_data_sources()
    source_name = submitted_values().get("source_name") or data_sources[0]
    from_dt_str = submitted_values().get("from_dt", "").strip()
    to_dt_str = submitted_values().get("to_dt", "").strip()
    zoom_from_dt_str = submitted_values().get("zoom_from_dt", "").strip()
    zoom_to_dt_str = submitted_values().get("zoom_to_dt", "").strip()

    page_state = {
        "data_sources": data_sources,
        "source_name": source_name,
        "full_glucose_df": None,
        "selected_glucose_df": None,
        "dataset_from_str": "",
        "dataset_to_str": "",
        "from_dt_str": from_dt_str,
        "to_dt_str": to_dt_str,
        "zoom_from_dt_str": zoom_from_dt_str,
        "zoom_to_dt_str": zoom_to_dt_str,
        "zoom_window_ms": None,
        "error_message": None,
    }

    try:
        full_glucose_df = load_glucose_dataframe(source_name)
        dataset_from_str = full_glucose_df["timestamp"].min().strftime(DATETIME_FORMAT)
        dataset_to_str = full_glucose_df["timestamp"].max().strftime(DATETIME_FORMAT)
        from_dt_str = from_dt_str or dataset_from_str
        to_dt_str = to_dt_str or dataset_to_str
        page_state.update(
            full_glucose_df=full_glucose_df,
            dataset_from_str=dataset_from_str,
            dataset_to_str=dataset_to_str,
            from_dt_str=from_dt_str,
            to_dt_str=to_dt_str,
        )
        # The dataset bounds are shown rounded to the minute: do not crop when they are selected
        from_dt = None if from_dt_str == dataset_from_str else parse_datetime(from_dt_str)
        to_dt = None if to_dt_str == dataset_to_str else parse_datetime(to_dt_str)
        selected_glucose_df = filter_by_time_range(full_glucose_df, from_dt, to_dt)
        if selected_glucose_df.empty:
            page_state["error_message"] = "No data points in the selected time range."
        else:
            page_state["selected_glucose_df"] = selected_glucose_df
            zoom_from, zoom_to, zoom_window_ms = resolve_zoom_range(
                selected_glucose_df, zoom_from_dt_str, zoom_to_dt_str
            )
            page_state.update(
                zoom_from_dt_str=zoom_from.strftime(DATETIME_FORMAT),
                zoom_to_dt_str=zoom_to.strftime(DATETIME_FORMAT),
                zoom_window_ms=zoom_window_ms,
            )
    except Exception as load_error:
        page_state["error_message"] = str(load_error)

    return page_state


def shared_template_arguments(mode: Mode, page_state: dict) -> dict:
    navigation_query = urlencode({
        "source_name": page_state["source_name"],
        "from_dt": page_state["from_dt_str"],
        "to_dt": page_state["to_dt_str"],
        "zoom_from_dt": page_state["zoom_from_dt_str"],
        "zoom_to_dt": page_state["zoom_to_dt_str"],
    })
    return {
        "mode": mode,
        "modes": list(MODES.values()),
        "navigation_query": navigation_query,
        "data_sources": page_state["data_sources"],
        "source_name": page_state["source_name"],
        "from_dt_str": page_state["from_dt_str"],
        "to_dt_str": page_state["to_dt_str"],
        "zoom_from_dt_str": page_state["zoom_from_dt_str"],
        "zoom_to_dt_str": page_state["zoom_to_dt_str"],
        "dataset_from_str": page_state["dataset_from_str"],
        "dataset_to_str": page_state["dataset_to_str"],
    }


@app.route("/")
def root():
    return redirect("/smoothing")


# ---------------------------------------------------------------------------
# Visualize
# ---------------------------------------------------------------------------

def format_metrics(mode: Mode, metric_values: dict[str, float] | None) -> list[dict]:
    """Metric cards of a mode; the value is None when there is nothing to measure."""
    return [
        {
            "id": metric.identifier,
            "label": metric.label,
            "value": (
                None if metric_values is None
                else f"{metric_values[metric.identifier]:.{metric.decimals}f}"
            ),
            "unit": metric.unit,
            "description": metric.description,
        }
        for metric in mode.metrics
    ]


@app.route("/<mode_name>", methods=["GET", "POST"])
def visualize(mode_name: str):
    mode = resolve_mode(mode_name)
    page_state = load_page_state()
    error_message = page_state["error_message"]

    default_filter_key = next(iter(mode.filters))
    filter_key = submitted_values().get("filter_key", default_filter_key)
    if filter_key not in mode.filters:
        filter_key = default_filter_key
    filter_class = mode.filters[filter_key]

    window_pre = DEFAULT_WINDOW_PRE
    window_post = DEFAULT_WINDOW_POST
    extra_arguments = dict(filter_class.default_extra_arguments)
    extra_args_json = submitted_values().get("extra_args", json.dumps(extra_arguments))
    plots: list[dict] = []
    metrics = format_metrics(mode, None)
    filter_description = filter_class.display_name

    if error_message is None:
        try:
            window_pre = int(submitted_values().get("window_pre", DEFAULT_WINDOW_PRE))
            window_post = int(submitted_values().get("window_post", DEFAULT_WINDOW_POST))
        except ValueError:
            error_message = "window_pre and window_post must be integers."

    if error_message is None:
        try:
            extra_arguments = json.loads(extra_args_json)
            if not isinstance(extra_arguments, dict):
                error_message = "Extra args must be a JSON object."
        except json.JSONDecodeError as parse_error:
            error_message = f"Invalid JSON in extra args: {parse_error}"

    if error_message is None:
        try:
            selected_glucose_df = page_state["selected_glucose_df"]
            glucose_signal = selected_glucose_df["mg/dL"].to_numpy(dtype=float)
            sample_interval_minutes = infer_sample_interval_minutes(selected_glucose_df)
            glucose_filter = build_filter(
                filter_class, window_pre, window_post, extra_arguments, sample_interval_minutes
            )
            filter_output = apply_filter(glucose_filter, glucose_signal)
            filter_description = str(glucose_filter)

            if mode.identifier == "smoothing":
                is_unfiltered = filter_key == "none"
                plots = build_smoothing_plots(
                    selected_glucose_df, glucose_signal,
                    None if is_unfiltered else filter_output,
                    page_state["zoom_window_ms"],
                )
                show_metrics = not is_unfiltered
            else:
                is_raw_difference = filter_key == "raw"
                smoothed_signal = (
                    glucose_filter.smoothing_filter.smooth(glucose_signal)
                    if isinstance(glucose_filter, SmoothedDifferenceFilter) else None
                )
                raw_rate_of_change = (
                    None if is_raw_difference
                    else backward_difference(glucose_signal, sample_interval_minutes)
                )
                plots = build_derivative_plots(
                    selected_glucose_df, glucose_signal, smoothed_signal,
                    filter_output, raw_rate_of_change,
                    page_state["zoom_window_ms"],
                )
                show_metrics = True

            if show_metrics:
                metrics = format_metrics(mode, compute_metric_values(
                    mode, glucose_signal, filter_output, sample_interval_minutes
                ))
        except Exception as filter_error:
            error_message = str(filter_error)

    return render_template(
        "index.html",
        **shared_template_arguments(mode, page_state),
        show_zoom_fields=True,
        filter_options=[
            (option_key, option_class.display_name)
            for option_key, option_class in mode.filters.items()
        ],
        filter_key=filter_key,
        filter_defaults={
            option_key: option_class.default_extra_arguments
            for option_key, option_class in mode.filters.items()
        },
        windowless_filter_keys=[
            option_key for option_key, option_class in mode.filters.items()
            if not option_class.takes_window_arguments
        ],
        window_pre=window_pre,
        window_post=window_post,
        extra_args_json=extra_args_json,
        filter_display_name=filter_class.display_name,
        filter_description=filter_description,
        plots=plots,
        metrics=metrics,
        error_message=error_message,
    )


# ---------------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------------

MOVING_AVERAGE_PARAMETER_GRID: list[dict] = [
    {"window_pre": window_pre, "window_post": window_post}
    for window_pre in range(0, 11)
    for window_post in range(0, 11)
    if window_pre + window_post > 0
]

# Symmetric windows, plus trailing windows that use no samples after the current one
SAVITZKY_GOLAY_PARAMETER_GRID: list[dict] = [
    {"window_pre": window_pre, "window_post": window_post, "polyorder": polyorder}
    for window_pre, window_post in (
        [(half_window, half_window) for half_window in range(1, 16)]
        + [(trailing_window, 0) for trailing_window in range(2, 16)]
    )
    for polyorder in [2, 3, 4]
    if (window_pre + window_post + 1) > polyorder
]

SWEEP_PARAMETER_GRIDS: dict[str, list[dict]] = {
    "savgol": SAVITZKY_GOLAY_PARAMETER_GRID,
    "ma": MOVING_AVERAGE_PARAMETER_GRID,
    "ma_difference": MOVING_AVERAGE_PARAMETER_GRID,
    "savgol_difference": SAVITZKY_GOLAY_PARAMETER_GRID,
    "savgol_derivative": SAVITZKY_GOLAY_PARAMETER_GRID,
}


def sweepable_filter_keys(mode: Mode) -> list[str]:
    return [filter_key for filter_key in mode.filters if filter_key in SWEEP_PARAMETER_GRIDS]


def params_to_color(params: dict) -> str:
    """Derive a stable, saturated color from the hash of a parameter dict."""
    param_str = json.dumps(params, sort_keys=True)
    hash_bytes = hashlib.md5(param_str.encode()).digest()
    hue = (hash_bytes[0] * 256 + hash_bytes[1]) / 65536
    red, green, blue = colorsys.hls_to_rgb(hue, 0.52, 0.78)
    return f"rgb({int(red * 255)},{int(green * 255)},{int(blue * 255)})"


def run_sweep(
    mode: Mode,
    glucose_signal: np.ndarray,
    sample_interval_minutes: float,
    selected_filter_keys: list[str],
) -> dict[str, list[dict]]:
    sweep_results: dict[str, list[dict]] = {}
    for filter_key in sweepable_filter_keys(mode):
        if filter_key not in selected_filter_keys:
            continue
        points = []
        for params in SWEEP_PARAMETER_GRIDS[filter_key]:
            extra_arguments = {
                argument_name: argument_value
                for argument_name, argument_value in params.items()
                if argument_name not in ("window_pre", "window_post")
            }
            try:
                glucose_filter = build_filter(
                    mode.filters[filter_key],
                    params["window_pre"],
                    params["window_post"],
                    extra_arguments,
                    sample_interval_minutes,
                )
                filter_output = apply_filter(glucose_filter, glucose_signal)
                points.append({
                    "params": params,
                    "color": params_to_color(params),
                    "label": ", ".join(f"{key}={val}" for key, val in params.items()),
                    "metric_values": compute_metric_values(
                        mode, glucose_signal, filter_output, sample_interval_minutes
                    ),
                })
            except ValueError:
                pass  # skip invalid parameter combinations
        sweep_results[filter_key] = points
    return sweep_results


def build_sweep_plots(mode: Mode, sweep_results: dict[str, list[dict]]) -> dict[str, str]:
    """One 3D scatter plot per filter, on the first three metrics of the mode."""
    import plotly.graph_objects as go

    x_metric, y_metric, z_metric = mode.metrics[:3]
    hover_lines = [
        f"{metric.label}: %{{{axis_name}:.{metric.decimals}f}} {metric.unit}"
        for axis_name, metric in (("x", x_metric), ("y", y_metric), ("z", z_metric))
    ]

    plots: dict[str, str] = {}
    for filter_key, points in sweep_results.items():
        if not points:
            continue
        fig = go.Figure(data=[go.Scatter3d(
            x=[point["metric_values"][x_metric.identifier] for point in points],
            y=[point["metric_values"][y_metric.identifier] for point in points],
            z=[point["metric_values"][z_metric.identifier] for point in points],
            mode="markers",
            marker=dict(size=5, color=[point["color"] for point in points]),
            text=[point["label"] for point in points],
            hovertemplate="<b>%{text}</b><br>" + "<br>".join(hover_lines) + "<extra></extra>",
        )])
        fig.update_layout(
            scene=dict(
                xaxis_title=f"{x_metric.label} ({x_metric.unit})",
                yaxis_title=f"{y_metric.label} ({y_metric.unit})",
                zaxis_title=f"{z_metric.label} ({z_metric.unit})",
                bgcolor="#fafafa",
            ),
            margin=dict(l=0, r=0, t=10, b=0),
            height=520,
            paper_bgcolor="#ffffff",
        )
        plots[mode.filters[filter_key].display_name] = fig.to_html(
            include_plotlyjs=False, full_html=False
        )
    return plots


@app.route("/<mode_name>/sweep", methods=["GET", "POST"])
def sweep(mode_name: str):
    mode = resolve_mode(mode_name)
    page_state = load_page_state()
    error_message = page_state["error_message"]
    sweep_plots = None

    all_filter_keys = sweepable_filter_keys(mode)
    selected_filter_keys = request.form.getlist("selected_filters") or all_filter_keys

    if request.method == "POST" and error_message is None:
        try:
            selected_glucose_df = page_state["selected_glucose_df"]
            glucose_signal = selected_glucose_df["mg/dL"].to_numpy(dtype=float)
            sample_interval_minutes = infer_sample_interval_minutes(selected_glucose_df)
            sweep_results = run_sweep(
                mode, glucose_signal, sample_interval_minutes, selected_filter_keys
            )
            sweep_plots = build_sweep_plots(mode, sweep_results)
        except Exception as sweep_error:
            error_message = str(sweep_error)

    return render_template(
        "sweep.html",
        **shared_template_arguments(mode, page_state),
        available_filters=[
            (filter_key, mode.filters[filter_key].display_name) for filter_key in all_filter_keys
        ],
        selected_filters=selected_filter_keys,
        sweep_plots=sweep_plots,
        error_message=error_message,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5050)
