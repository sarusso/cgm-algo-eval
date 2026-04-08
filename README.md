# cgm-algo-eval

Applies signal filters to CGM glucose data and computes evaluation metrics.

## Setup

    $ ./setup.sh

## Usage

    $ ./run.sh

or

    $ python3 evaluate.py <csv> [--filter {savgol,ma}] [--window-pre N] [--window-post N] [--polyorder N] [--preprocessor {none,log}]

The CSV must have `timestamp` and `mg/dL` columns. `data/BUT_CGM_155002.csv` is an example recording; see `data/README.md` for its source and license.

## Examples

Savitzky-Golay filter with symmetric window of 5+5+1=11 points:

```bash
$ python3 evaluate.py data/BUT_CGM_155002.csv --filter savgol --window-pre 5 --window-post 5
Preprocessor : IdentityPreprocessor
Filter       : SavitzkyGolayFilter(pre=5, post=5, polyorder=3)
Points       : 2887
Mean point distance (MAE vs original): 2.5302 mg/dL
```

Moving average with the same window (supports asymmetric windows):

```bash
$ python3 evaluate.py data/BUT_CGM_155002.csv --filter ma --window-pre 5 --window-post 5
Preprocessor : IdentityPreprocessor
Filter       : MovingAverageFilter(pre=5, post=5)
Points       : 2887
Mean point distance (MAE vs original): 4.6918 mg/dL
```

## Filters

| Filter | `--filter` | Asymmetric window |
|---|---|---|
| Savitzky-Golay | `savgol` | No — raises `ValueError` |
| Moving Average | `ma` | Yes |

## Metrics

- **Mean point distance** — mean absolute error between the original and filtered signal (mg/dL).

The web app also shows the mean absolute first difference (MAFD) and the non-physiologic transition score (NPTS) of the filtered signal.
