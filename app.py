"""Flask web app for interactive glucose filter evaluation."""

from __future__ import annotations

import colorsys
import glob
import hashlib
import importlib.resources
import json
import os

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_from_directory
from timeseria.datastructures import DataTimePoint, TimeSeries

from evaluate import (
    IdentityFilter,
    IdentityPreprocessor,
    LogScalePreprocessor,
    MovingAverageFilter,
    SavitzkyGolayFilter,
    mean_point_distance,
    mean_absolute_first_difference,
    non_physiologic_transition_score,
    NPTS_THRESHOLD_MG_DL,
)

app = Flask(__name__)

import timeseria
TIMESERIA_STATIC = str(importlib.resources.files(timeseria) / "static")

DATA_DIR = "data"

FILTER_DEFAULTS = {
    "none": {},
    "savgol": {"polyorder": 3},
    "ma": {},
}

DATETIME_FORMAT = "%Y-%m-%d %H:%M"


@app.route("/timeseria-static/js/<path:filename>")
def timeseria_js(filename):
    return send_from_directory(TIMESERIA_STATIC + "/js", filename)


@app.route("/timeseria-static/css/<path:filename>")
def timeseria_css(filename):
    return send_from_directory(TIMESERIA_STATIC + "/css", filename)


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


def build_timeseries(glucose_df: pd.DataFrame, filtered_signal: np.ndarray) -> TimeSeries:
    points = [
        DataTimePoint(
            t=int(row["timestamp"].timestamp()),
            data={
                "original": float(row["mg/dL"]),
                "filtered": float(filtered_signal[idx]),
            },
        )
        for idx, (_, row) in enumerate(glucose_df.iterrows())
    ]
    return TimeSeries(*points)


def build_filter(filter_name: str, window_pre: int, window_post: int, extra_args: dict):
    if filter_name == "none":
        return IdentityFilter()
    elif filter_name == "savgol":
        polyorder = int(extra_args.get("polyorder", FILTER_DEFAULTS["savgol"]["polyorder"]))
        return SavitzkyGolayFilter(window_pre=window_pre, window_post=window_post, polyorder=polyorder)
    elif filter_name == "ma":
        return MovingAverageFilter(window_pre=window_pre, window_post=window_post)
    else:
        raise ValueError(f"Unknown filter: {filter_name!r}")


def build_preprocessor(preprocessor_name: str):
    if preprocessor_name == "log":
        return LogScalePreprocessor()
    return IdentityPreprocessor()


def parse_datetime(raw: str) -> pd.Timestamp | None:
    raw = raw.strip()
    if not raw:
        return None
    return pd.Timestamp(raw)


# ---------------------------------------------------------------------------
# Dygraphs monkey-patching
# ---------------------------------------------------------------------------

# drawCallback fires on every redraw (including range selector), unlike
# zoomCallback which only fires for drag-zoom on the main chart.
_DRAW_CALLBACK_ANCHOR = "animatedZooms: true,"
_DRAW_CALLBACK_SNIPPET = (
    "animatedZooms: true,\n"
    "drawCallback: function(g, is_initial) {"
    " if (!is_initial) { var xr = g.xAxisRange(); updateDatePickersFromZoom(xr[0], xr[1]); }"
    " },"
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
    var fromPicker = document.getElementById('from_dt')._flatpickr;
    var toPicker   = document.getElementById('to_dt')._flatpickr;
    if (fromPicker) fromPicker.setDate(msToUTCString(minDateMs), false);
    if (toPicker)   toPicker.setDate(msToUTCString(maxDateMs),   false);
}
</script>
"""


def _timestamp_to_ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def compute_metrics(glucose_signal: np.ndarray, filtered_signal: np.ndarray) -> list[dict]:
    return [
        {
            "id": "mae",
            "label": "MAE",
            "value": f"{mean_point_distance(glucose_signal, filtered_signal):.4f}",
            "unit": "mg/dL",
            "description": "Mean absolute error — point-by-point average distance between original and filtered signal",
        },
        {
            "id": "mafd",
            "label": "MAFD",
            "value": f"{mean_absolute_first_difference(filtered_signal):.4f}",
            "unit": "mg/dL",
            "description": "Mean absolute first difference — average step-to-step change of the filtered signal (roughness)",
        },
        {
            "id": "npts",
            "label": "NPTS",
            "value": f"{non_physiologic_transition_score(filtered_signal):.1f}",
            "unit": "mg/dL",
            "description": f"Non-physiologic transition score — total excess above {NPTS_THRESHOLD_MG_DL:.0f} mg/dL per 5-min step",
        },
    ]


def patch_plot_html(plot_html: str, date_window: tuple[int, int] | None) -> str:
    """Inject drawCallback (always) and optionally dateWindow into Dygraphs HTML."""
    if _DRAW_CALLBACK_ANCHOR not in plot_html:
        return plot_html

    patched = plot_html.replace(_DRAW_CALLBACK_ANCHOR, _DRAW_CALLBACK_SNIPPET, 1)

    if date_window is not None:
        from_ms, to_ms = date_window
        patched = patched.replace(
            _DATE_WINDOW_ANCHOR,
            f"dateWindow: [{from_ms}, {to_ms}],\n{_DATE_WINDOW_ANCHOR}",
            1,
        )

    return _JS_HELPERS + patched


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    data_sources = available_data_sources()
    source_name = data_sources[0]

    filter_name = "none"
    window_pre = 5
    window_post = 5
    preprocessor_name = "none"
    view_mode = "filter"
    extra_args_json = json.dumps(FILTER_DEFAULTS["none"])
    from_dt_str = ""
    to_dt_str = ""
    error_message = None
    plot_html = None
    metrics = []

    full_glucose_df = None
    dataset_from_str = ""
    dataset_to_str = ""

    try:
        if request.method == "POST":
            source_name = request.form.get("source_name", source_name)

        full_glucose_df = load_glucose_dataframe(source_name)
        dataset_from_str = full_glucose_df["timestamp"].min().strftime(DATETIME_FORMAT)
        dataset_to_str = full_glucose_df["timestamp"].max().strftime(DATETIME_FORMAT)
    except Exception as load_error:
        error_message = str(load_error)

    if request.method == "POST" and full_glucose_df is not None:
        filter_name = request.form.get("filter_name", "savgol")
        preprocessor_name = request.form.get("preprocessor_name", "none")
        view_mode = request.form.get("view_mode", "load")
        extra_args_json = request.form.get("extra_args", "{}")
        from_dt_str = request.form.get("from_dt", "")
        to_dt_str = request.form.get("to_dt", "")

        try:
            window_pre = int(request.form.get("window_pre", 5))
            window_post = int(request.form.get("window_post", 5))
        except ValueError:
            error_message = "window_pre and window_post must be integers."

        if error_message is None:
            try:
                extra_args = json.loads(extra_args_json)
            except json.JSONDecodeError as parse_error:
                error_message = f"Invalid JSON in extra args: {parse_error}"
                extra_args = {}

        if error_message is None:
            try:
                from_dt = parse_datetime(from_dt_str)
                to_dt = parse_datetime(to_dt_str)

                if view_mode == "filter":
                    # Render full dataset, zoom client-side via dateWindow
                    plot_df = full_glucose_df
                    date_window = (
                        _timestamp_to_ms(from_dt) if from_dt else _timestamp_to_ms(full_glucose_df["timestamp"].min()),
                        _timestamp_to_ms(to_dt)   if to_dt   else _timestamp_to_ms(full_glucose_df["timestamp"].max()),
                    )
                else:
                    # Slice server-side, no dateWindow needed
                    plot_df = filter_by_time_range(full_glucose_df, from_dt, to_dt)
                    date_window = None

                if plot_df.empty:
                    error_message = "No data points in the selected time range."
                else:
                    glucose_filter = build_filter(filter_name, window_pre, window_post, extra_args)
                    preprocessor = build_preprocessor(preprocessor_name)
                    glucose_signal = plot_df["mg/dL"].to_numpy(dtype=float)
                    transformed_signal = preprocessor.forward(glucose_signal)
                    filtered_transformed_signal = glucose_filter.apply(transformed_signal)
                    filtered_signal = preprocessor.inverse(filtered_transformed_signal)
                    timeseries = build_timeseries(plot_df, filtered_signal)
                    plot_html = patch_plot_html(timeseries.plot(html=True), date_window)
                    if filter_name != "none":
                        metrics = compute_metrics(glucose_signal, filtered_signal)

            except Exception as filter_error:
                error_message = str(filter_error)

    elif full_glucose_df is not None:
        try:
            glucose_signal = full_glucose_df["mg/dL"].to_numpy(dtype=float)
            timeseries = build_timeseries(full_glucose_df, glucose_signal)
            plot_html = patch_plot_html(timeseries.plot(html=True), date_window=None)
            from_dt_str = dataset_from_str
            to_dt_str = dataset_to_str
        except Exception as render_error:
            error_message = str(render_error)

    return render_template(
        "index.html",
        data_sources=data_sources,
        source_name=source_name,
        filter_name=filter_name,
        window_pre=window_pre,
        window_post=window_post,
        preprocessor_name=preprocessor_name,
        view_mode=view_mode,
        extra_args_json=extra_args_json,
        filter_defaults=FILTER_DEFAULTS,
        from_dt_str=from_dt_str,
        to_dt_str=to_dt_str,
        dataset_from_str=dataset_from_str,
        dataset_to_str=dataset_to_str,
        plot_html=plot_html,
        metrics=metrics,
        error_message=error_message,
    )


# ---------------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------------

SWEEP_FILTER_DISPLAY_NAMES: dict[str, str] = {
    "savgol": "Savitzky-Golay",
    "ma": "Moving Average",
}

SWEEP_PARAMS: dict[str, list[dict]] = {
    "savgol": [
        {"window_pre": w, "window_post": w, "polyorder": p}
        for w in range(1, 16)
        for p in [2, 3, 4]
        if (2 * w + 1) > p
    ],
    "ma": [
        {"window_pre": pre, "window_post": post}
        for pre in range(0, 11)
        for post in range(0, 11)
        if pre + post > 0
    ],
}


def params_to_color(params: dict) -> str:
    """Derive a stable, saturated color from the hash of a parameter dict."""
    param_str = json.dumps(params, sort_keys=True)
    hash_bytes = hashlib.md5(param_str.encode()).digest()
    hue = (hash_bytes[0] * 256 + hash_bytes[1]) / 65536
    red, green, blue = colorsys.hls_to_rgb(hue, 0.52, 0.78)
    return f"rgb({int(red * 255)},{int(green * 255)},{int(blue * 255)})"


def run_sweep(glucose_signal: np.ndarray, selected_filters: list[str] | None = None) -> dict[str, list[dict]]:
    active_filters = selected_filters if selected_filters else list(SWEEP_PARAMS.keys())
    sweep_results: dict[str, list[dict]] = {}
    for filter_name, param_list in SWEEP_PARAMS.items():
        if filter_name not in active_filters:
            continue
        points = []
        for params in param_list:
            try:
                glucose_filter = build_filter(
                    filter_name,
                    params.get("window_pre", 0),
                    params.get("window_post", 0),
                    params,
                )
                filtered_signal = glucose_filter.apply(glucose_signal)
                points.append({
                    "params": params,
                    "color": params_to_color(params),
                    "label": ", ".join(f"{key}={val}" for key, val in params.items()),
                    "mae":  mean_point_distance(glucose_signal, filtered_signal),
                    "mafd": mean_absolute_first_difference(filtered_signal),
                    "npts": non_physiologic_transition_score(filtered_signal),
                })
            except ValueError:
                pass  # skip invalid parameter combinations
        sweep_results[filter_name] = points
    return sweep_results


def build_sweep_plots(sweep_results: dict[str, list[dict]]) -> dict[str, str]:
    import plotly.graph_objects as go

    plots: dict[str, str] = {}
    for filter_name, points in sweep_results.items():
        if not points:
            continue
        fig = go.Figure(data=[go.Scatter3d(
            x=[point["mae"]  for point in points],
            y=[point["mafd"] for point in points],
            z=[point["npts"] for point in points],
            mode="markers",
            marker=dict(size=5, color=[point["color"] for point in points]),
            text=[point["label"] for point in points],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "MAE: %{x:.4f} mg/dL<br>"
                "MAFD: %{y:.4f} mg/dL<br>"
                "NPTS: %{z:.1f} mg/dL"
                "<extra></extra>"
            ),
        )])
        fig.update_layout(
            scene=dict(
                xaxis_title="MAE (mg/dL)",
                yaxis_title="MAFD (mg/dL)",
                zaxis_title="NPTS (mg/dL)",
                bgcolor="#fafafa",
            ),
            margin=dict(l=0, r=0, t=10, b=0),
            height=520,
            paper_bgcolor="#ffffff",
        )
        plots[SWEEP_FILTER_DISPLAY_NAMES.get(filter_name, filter_name)] = fig.to_html(
            include_plotlyjs=False, full_html=False
        )
    return plots


@app.route("/sweep", methods=["GET", "POST"])
def sweep():
    data_sources = available_data_sources()
    source_name = data_sources[0]
    view_mode = "filter"
    from_dt_str = ""
    to_dt_str = ""
    dataset_from_str = ""
    dataset_to_str = ""
    error_message = None
    sweep_plots = None
    all_filters = list(SWEEP_PARAMS.keys())
    selected_filters = all_filters  # default: all checked

    try:
        if request.method == "POST":
            source_name = request.form.get("source_name", source_name)
            view_mode = request.form.get("view_mode", "filter")
            from_dt_str = request.form.get("from_dt", "")
            to_dt_str = request.form.get("to_dt", "")
            selected_filters = request.form.getlist("selected_filters") or all_filters

        full_glucose_df = load_glucose_dataframe(source_name)
        dataset_from_str = full_glucose_df["timestamp"].min().strftime(DATETIME_FORMAT)
        dataset_to_str   = full_glucose_df["timestamp"].max().strftime(DATETIME_FORMAT)

        if not from_dt_str:
            from_dt_str = dataset_from_str
        if not to_dt_str:
            to_dt_str = dataset_to_str

    except Exception as load_error:
        error_message = str(load_error)
        full_glucose_df = None

    if request.method == "POST" and full_glucose_df is not None and error_message is None:
        try:
            from_dt = parse_datetime(from_dt_str)
            to_dt   = parse_datetime(to_dt_str)

            if view_mode == "load":
                plot_df = filter_by_time_range(full_glucose_df, from_dt, to_dt)
            else:
                plot_df = full_glucose_df

            if plot_df.empty:
                error_message = "No data points in the selected time range."
            else:
                glucose_signal = plot_df["mg/dL"].to_numpy(dtype=float)
                sweep_results = run_sweep(glucose_signal, selected_filters)
                sweep_plots = build_sweep_plots(sweep_results)
        except Exception as sweep_error:
            error_message = str(sweep_error)

    return render_template(
        "sweep.html",
        data_sources=data_sources,
        source_name=source_name,
        view_mode=view_mode,
        from_dt_str=from_dt_str,
        to_dt_str=to_dt_str,
        dataset_from_str=dataset_from_str,
        dataset_to_str=dataset_to_str,
        available_filters=list(SWEEP_FILTER_DISPLAY_NAMES.items()),
        selected_filters=selected_filters,
        sweep_plots=sweep_plots,
        error_message=error_message,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5050)
