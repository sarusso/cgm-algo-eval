# CGM Algo Eval

A framework for testing and comparing algorithms that work on CGM glucose data. Each kind of algorithm is a mode, with its own algorithms and its own metrics, available from the command line and through an interactive web app.

There are two modes so far, both for filters:

- **Smoothing** — a smoothing filter takes the glucose signal and returns a smoothed glucose signal (mg/dL).
- **Derivative** — a derivative filter takes the glucose signal and returns its rate of change (mg/dL/min). Some derivative filters are a smoothing filter followed by a difference.

## Setup

```bash
./setup.sh
```

This creates a virtualenv in `venv/` and installs the pinned dependencies from `requirements.txt`. The command-line tool needs only `numpy`, `pandas` and `scipy`; `flask`, `timeseria` and `plotly` are for the web app, and `pytest` for the tests.

The commands below assume the virtualenv is active (`source venv/bin/activate`).

## Data

Input CSVs must have `timestamp` and `mg/dL` columns; other columns are ignored. The web app lists every `*.csv` file in `data/` as a data source.

`data/BUT_CGM_155002.csv` is an example recording from a Dexcom G7 sensor; see `data/README.md` for its source and license.

Samples are assumed to be evenly spaced. The web app takes the spacing from the timestamps (their median difference); the command line assumes 5 minutes unless told otherwise. Gaps in the data are not handled.

## Windows

Every filter works on a window of `window_pre` samples before the current one and `window_post` samples after it. A filter with `window_post = 0` uses no later samples, so it can run in real time; any other filter is retrospective.

## Smoothing filters

| Filter | Key | Extra arguments | Notes |
|---|---|---|---|
| Savitzky-Golay | `savgol` | `polyorder` (default 3) | Polynomial fitted over the window; the window must hold more samples than `polyorder` |
| Moving Average | `ma` | — | Mean over the window; the window shrinks at the edges of the data |
| None | `none` | — | Returns the signal unchanged |

## Derivative filters

| Filter | Key | Extra arguments | Notes |
|---|---|---|---|
| Raw difference | `raw` | — | Difference between consecutive samples, with no smoothing; the noisy baseline. Takes no window |
| Moving Average + difference | `ma_difference` | — | Moving average, then the difference |
| Savitzky-Golay + difference | `savgol_difference` | `polyorder` (default 3) | Savitzky-Golay smoothing, then the difference |
| Savitzky-Golay derivative | `savgol_derivative` | `polyorder` (default 3) | Slope of the polynomial fitted over the window; with `polyorder` 1 it is the regression slope |

For the "+ difference" filters the window and extra arguments are those of the smoothing filter; the difference reaches one further sample into the past.

## Metrics

Smoothing mode:

| Metric | Computed on | Meaning |
|---|---|---|
| **MAE** — mean point distance | original vs filtered | Mean absolute error between the two signals (mg/dL) |
| **MAFD** — mean absolute first difference | filtered | Average step-to-step change, a measure of roughness (mg/dL) |
| **NPTS** — non-physiologic transition score | filtered | Sum of the per-step excesses above 25 mg/dL per 5-minute sample |

Derivative mode:

| Metric | Computed on | Meaning |
|---|---|---|
| **Rate roughness** | rate of change | Average change of the rate from one sample to the next; high means a jittery trend (mg/dL/min) |
| **Non-physiologic rate** | rate of change | Sum of the excesses of the absolute rate above 5 mg/dL/min |
| **Projection error (15 min)** | original and rate of change | Mean absolute error of `glucose + rate × 15 min` against the glucose measured 15 minutes later (mg/dL) |

The projection error has a floor above zero, because glucose does not move in straight lines; use it to rank filters, not as an absolute accuracy. Filters with `window_post > 0` have already seen part of the projected interval, so compare them only with each other.

## Command line

```
python3 evaluate.py <csv> [--mode {smoothing,derivative}] [--filter KEY]
                          [--window-pre N] [--window-post N] [--polyorder N]
                          [--sample-interval-minutes M]
```

`--filter` takes a key from the tables above and must belong to the chosen mode. It defaults to `savgol` in smoothing mode and `savgol_derivative` in derivative mode.

Savitzky-Golay smoothing with a symmetric window of 5+5+1=11 points:

```bash
$ python3 evaluate.py data/BUT_CGM_155002.csv --filter savgol --window-pre 5 --window-post 5
Mode   : Smoothing
Filter : SavitzkyGolayFilter(pre=5, post=5, polyorder=3)
Points : 2887
MAE: 2.5302 mg/dL
MAFD: 2.2582 mg/dL
NPTS: 0.0 mg/dL
```

Savitzky-Golay derivative with the same window:

```bash
$ python3 evaluate.py data/BUT_CGM_155002.csv --mode derivative --filter savgol_derivative --window-pre 5 --window-post 5
Mode   : Derivative
Filter : SavitzkyGolayDerivativeFilter(pre=5, post=5, polyorder=3)
Points : 2887
Rate roughness: 0.2487 mg/dL/min
Non-physiologic rate: 0.00 mg/dL/min
Projection error (15 min): 6.3144 mg/dL
```

Moving average over a trailing window of 6+1 points, then the difference:

```bash
$ python3 evaluate.py data/BUT_CGM_155002.csv --mode derivative --filter ma_difference --window-pre 6 --window-post 0
Mode   : Derivative
Filter : MovingAverageDifferenceFilter(MovingAverageFilter(pre=6, post=0))
Points : 2887
Rate roughness: 0.1741 mg/dL/min
Non-physiologic rate: 0.00 mg/dL/min
Projection error (15 min): 10.6720 mg/dL
```

## Web app

```bash
./run.sh
```

Then open <http://localhost:5050>. The app runs in Flask debug mode and is meant for local use.

The switch at the top of the sidebar selects the mode (Smoothing or Derivative); the tabs below it select the page. The dataset and time range are kept when switching. The From and To dates crop the data: filters and metrics use only the samples in that range.

On the Visualize page, Zoomed from and Zoomed to follow the zoom of the plots and do not affect the metrics; editing them zooms the plots. The zoom is kept when a filter or parameter changes. "Load only this portion" copies the zoomed range into From and To, so that the data is cropped to what is on screen.

- **Visualize** (`/smoothing`, `/derivative`) — choose a filter, its window and extra arguments, then see the result with the metrics of the mode. Smoothing mode plots the original and filtered glucose. Derivative mode plots the glucose on top (with the smoothed signal for the "+ difference" filters) and the rate of change below it, with the raw difference in grey for reference.
- **Parameter search** (`/smoothing/sweep`, `/derivative/sweep`) — runs each selected filter over a grid of parameters and shows one 3D scatter plot per filter on the three metrics of the mode, one point per parameter combination.

Parameter grids:

| Filters | Parameters |
|---|---|
| Savitzky-Golay (smoothing, + difference, derivative) | symmetric windows of 1 to 15 points per side and trailing windows of 2 to 15 points, each with polynomial order 2, 3 or 4 |
| Moving Average (smoothing, + difference) | 0 to 10 points before and 0 to 10 after, excluding 0+0 |

## Code

| File | Contents |
|---|---|
| `smoothing_filters.py` | `SmoothingFilter` and its filters |
| `derivative_filters.py` | `DerivativeFilter` and its filters |
| `metrics.py` | Metric functions and the metric list of each mode |
| `modes.py` | The two modes, and building and running any filter |
| `evaluate.py` | Command line |
| `app.py`, `templates/` | Web app |

To add a "smoothing + difference" derivative filter, subclass `SmoothedDifferenceFilter`, set its `smoothing_filter_class`, and add it to `DERIVATIVE_FILTERS`:

```python
class MovingAverageDifferenceFilter(SmoothedDifferenceFilter):
    smoothing_filter_class = MovingAverageFilter
```

## Tests

```bash
python3 -m pytest
```
