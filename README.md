<h1><img src="docs/assets/bubblegum.svg" alt="Bubblegum logo" width="64" align="middle"> Bubblegum</h1>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Security](https://github.com/cgrodrigues/bubblegum-/actions/workflows/security.yml/badge.svg)](https://github.com/cgrodrigues/bubblegum-/actions/workflows/security.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/data-pandas-150458.svg)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E.svg)](https://scikit-learn.org/)
[![Detectors: 5](https://img.shields.io/badge/detectors-5-ff69b4.svg)](#algorithms)
[![Config: YAML](https://img.shields.io/badge/config-YAML-CB171E.svg)](config.yaml)

**Bubblegum** is a small batch tool that finds anomalies in time series. Drop
CSV files in a folder, run one command, and get back a file that says which
observations look wrong, how far they are from what was expected, and why.

It works on any series with a timestamp and a value: traffic per operator and
country, metrics per server, sales per store and product, readings per sensor.
You say which [columns identify a series](#key-columns) and it builds one
series per combination of them, each with its own model, trained on its own
history, so there is nothing to train or deploy beforehand. The sampling step
is detected from the data, from minutes to months, and the seasonal cycle and
the windows [follow from it](#sampling-step). Values may be negative.

A chosen period is scored with one of [five detectors](#algorithms):
**Isolation Forest**, an **Autoencoder**, a **robust z-score**, a
**level-shift** detector and a **forecast with expected bands**, alone or
[voting together](#voting). It runs on a laptop with NumPy, pandas and
scikit-learn; it needs neither a GPU nor a deep-learning framework.

What sets it apart from a library is the shape: folders of files in, folders of
files out, thousands of independent series in one run, and a result that
explains itself.

Bubblegum started as a detector for roaming traffic, and that is still its
worked example: the default columns are `operator`, `country` and
`dynamic_series`, and the sample data generator produces roaming series.

New here? The [Quickstart](QUICKSTART.md) goes from zero to the first result
in 5 minutes, with generated sample data.

## Contents

| File | Purpose |
|---|---|
| `bubblegum.py` | The main script |
| `config.yaml` | All the configuration: algorithms, data quality, features, output |
| `generate_sample_data.py` | Sample data generator: roaming series with known anomalies |
| `requirements.txt` | Dependencies |
| `QUICKSTART.md` | 5-minute quick guide |
| `REAL_DATA.md` | Step-by-step test on real, labelled data, with the results |
| `LICENSE`, `NOTICE`, `AUTHORS` | Apache-2.0 license, copyright notice and authors |
| `docs/assets/bubblegum.svg` | The logo |
| `.github/workflows/security.yml` | Security checks on GitHub: Bandit on the code, pip-audit on the dependencies |

## Installation

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or directly: `pip install numpy pandas scikit-learn PyYAML`

The scripts are run directly (`./bubblegum.py`), so they need execute permission. Give it once, on Linux or macOS:

```bash
chmod +x bubblegum.py generate_sample_data.py
```

Without it the shell answers `Permission denied`.

## Usage

```bash
./bubblegum.py [options]
```

All parameters are optional. On Windows, where `chmod` does not apply, run it as `python bubblegum.py [options]`.

| Parameter | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | `./in` | Folder with the files to process |
| `--processed` | `-p` | `./processed` | Destination for files processed successfully |
| `--error` | `-e` | `./error` | Destination for files that failed |
| `--output` | `-o` | `./out` | Destination for the result files |
| `--config` | `-c` | `./config.yaml` | Configuration file |
| `--algorithm` | `-a` | `robust-zscore` | `robust-zscore`, `isolation-forest`, `autoencoder`, `level-shift` or `forecast`. Several, separated by commas, make them [vote](#voting) |
| `--min-votes` | `-m` | `majority` | With several algorithms, how many must flag an observation: `majority`, `any`, `all` or a number |
| `--period` | `-P` | `24` | Period to analyse (see below) |

Only the input folder has to exist: if it does not, the script stops with exit code 2. The processed, error and output folders are created when needed.

### The `--period` parameter

| Value | Meaning |
|---|---|
| `24` (or `last:24`) | The last 24 observations of each series |
| `all` | All observations |
| `"2026-12-17 00:00..2026-12-17 23:00"` | Timestamp range, both ends included |
| `"2026-12-17.."` | From a timestamp to the end |
| `"..2026-12-10"` | From the start up to a timestamp |

The "last N observations" are counted per series, not over the file as a whole. If a series stopped reporting three days ago, its last 24 observations are the ones from three days ago.

### Examples

```bash
# All defaults (robust z-score, last 24 observations)
./bubblegum.py

# Another detector, over the last 48 observations
./bubblegum.py -a autoencoder -P 48

# Sustained level shifts instead of single points
./bubblegum.py -a level-shift

# Forecast with an expected band for every observation
./bubblegum.py -a forecast

# Two detectors that must agree, with level shifts reported next to them
./bubblegum.py -a robust-zscore,forecast,level-shift

# Three detectors, anomaly when at least two of them flag it
./bubblegum.py -a robust-zscore,forecast,isolation-forest -m 2

# Custom folders and configuration, one specific day
./bubblegum.py -i /data/in -o /data/out -p /data/ok -e /data/ko \
    -c /etc/bubblegum/config.yaml -P "2026-12-17 00:00..2026-12-17 23:00"
```

## Input files

CSV with a header, a timestamp column, a value column and the columns that identify each series. With the default configuration (the names are configurable and case-insensitive):

```csv
operator,country,timestamp,value,dynamic_series
NorthTel,Norway,2026-12-17 22:00:00,412.50,count
NorthTel,Norway,2026-12-17 22:00:00,9120.00,duration
NorthTel,Norway,2026-12-17 22:00:00,251300.75,volume
```

Each `operator` + `country` + `dynamic_series` combination is an independent series, with its own model. The order of the columns in the file does not matter.

### Key columns

Which columns identify a series is set in `input.columns.keys`, and it can be any number of them:

```yaml
input:
  columns:
    keys: [operator, country, dynamic_series]   # the default
    timestamp: timestamp
    value: value
```

| `keys` | One series per |
|---|---|
| `[operator, country, dynamic_series]` | Operator, country and kind of traffic (the default) |
| `[server, metric]` | Server and metric |
| `[region, store, product]` | Product in each store |
| `[]` | File: the whole file is a single series |

The output and the summary carry the same key columns, with the names given in the config. A column of the file that is not listed is ignored; if that leaves several rows for the same series and timestamp, they are combined with `input.duplicates` (`sum` by default).

Configuration files written before `keys` existed, with `operator`, `country` and `series` under `input.columns`, still work and print a warning.

### Sampling step

The step between observations is detected from each file (`input.frequency: auto`), and the settings that are counted in observations follow from it when they are left as `auto`, which is the default:

| Data | Seasonal cycle (`seasonal_period`) | `rolling_window` | `autoencoder.window` | `forecast.lags` |
|---|---|---|---|---|
| Hourly | 24 (a day) | 24 | 24 | `[24, 48, 168]` |
| 15-minute | 96 (a day) | 96 | 48 | `[96, 192, 672]` |
| Daily | 7 (a week) | 7 | 14 | `[7, 14]` |
| Weekly | 52 (a year) | 8 | 8 | `[52]` |
| Monthly | 12 (a year) | 6 | 6 | `[12]` |
| Other or unknown | none (hourly values if the step is unknown) | 8 | 8 | none |

Any sub-daily step works like the hourly and 15-minute rows: the cycle is the day. The log shows what was chosen for each file (`automatic settings: ...`). Give a number instead of `auto` to decide yourself, for example `seasonal_period: 168` for a weekly cycle on hourly data.

### Negative values

Series do not have to be counts. Most detectors work in log(1 + value) by default, which turns deviations into ratios and suits counts and volumes, but a log is not defined below zero. A series with any negative value (temperatures, balances, differences) is therefore scored in its own units, without the log, whatever `log_transform` says; the Isolation Forest also leaves out its log-ratio feature for it. This is decided per series, so one file can mix both kinds. The summary file says which series were handled this way in `negative_values`.

## How it works

For each file in the input folder:

1. **Reading and validation.** Missing columns, an empty file or no valid timestamps send the file to the error folder, with an `.error.txt` next to it explaining why.
2. **Regularisation.** The frequency is inferred (or fixed in the config), the [settings that depend on it](#sampling-step) are chosen, and absent timestamps become missing values. Duplicated timestamps are aggregated.
3. **Missing values.** Handled with the configured method: `interpolate` (the default), `zero`, `mean`, `median`, `ffill`, `bfill` or `drop`.
4. **Minimums.** Series with fewer than 60 observations (configurable) or without enough training history are skipped and recorded in the summary file.
5. **Training and scoring.** The model trains on the history before the period and scores the requested period.
6. **Writing.** The result goes to the output folder and the original file to the processed folder.

### Expected value

An expected value is computed for each observation: the median of the same slot in the previous cycles (with hourly data, the same hour on the previous 7 days; with daily data, the same weekday on the previous 7 weeks). It is the basis for the explanatory columns of the output and for the model features.

### Algorithms

**Isolation Forest.** Works on the features in the `features` section of the config. By default there are three: deviation from the rolling mean, absolute deviation from the expected value and relative (log) deviation from the expected value. The threshold comes from the `contamination` parameter.

**Autoencoder.** Dense network (scikit-learn's `MLPRegressor`, trained to reproduce its own input) over sliding windows of the series. Each observation is represented by the window of the last observations (24 with hourly data), and the score is the reconstruction error of that observation. The threshold is robust (median + k × MAD of the training errors), so that it is not distorted by anomalies already present in the history. It needs neither PyTorch nor TensorFlow.

**Robust z-score.** The simplest detector, and the easiest to explain. It takes the deviation of each observation from its expected value (as a ratio, in log space) and expresses it in robust standard deviations: the median and MAD of the same deviation over the training data. An observation is an anomaly above `threshold` deviations (3.5 by default). It has no model to fit, so it is the fastest, and it is a good reference to judge the others against.

**Level shift.** Looks for sustained changes instead of single points: a partner whose traffic halves and stays there. It is a two-sided CUSUM over the same deviation the robust z-score uses. At each observation the deviation, minus a `slack`, is added to a running sum that only grows while the series stays on the same side of its expected value; the series is in a level shift while that sum is above `threshold`. The contribution of one observation is limited (`clip`), so a lone spike never triggers it, and it takes a few observations in a row to raise the alert (three to six on the sample data, with the defaults). The sum is capped, so the alert clears soon after the series returns to normal. It ignores isolated spikes and drops by design: use it together with one of the other detectors, not instead of them.

**Forecast.** Predicts a band for each observation and flags what falls outside it. Two gradient-boosted models (scikit-learn's `HistGradientBoostingRegressor` with quantile loss) learn a low and a high quantile of the value from the hour, the day of the week, the expected value and the values one or more cycles back (`lags`; with hourly data, one day, two days and one week). The score is the distance from the middle of that band, in half-widths. The threshold is calibrated on the most recent 30% of the training data, which the first fit does not see, as median + k × MAD of that distance; the models are then refitted on all the training data. Imputed values are left out of the fit. The output gets three more columns, `forecast`, `forecast_low` and `forecast_high`: the band outside which an observation is an anomaly. It is the only detector that learns the day of the week, so it copes best with weekly patterns once there are a few weeks of history.

In all of them, a higher `anomaly_score` means more anomalous, and the observation is an anomaly when `anomaly_score > threshold`.

| Detector | Finds | Does not find | Cost |
|---|---|---|---|
| `isolation-forest` | Points that are unusual on several features at once | Tends to flag more than the others | Medium |
| `autoencoder` | Points that break the recent shape of the series | Moderate surges | High |
| `robust-zscore` | Points far from the expected value | Slow, sustained changes | Very low |
| `level-shift` | Sustained moves away from the expected value | Isolated spikes and drops | Very low |
| `forecast` | Points outside the expected band; knows the day of the week | Needs more history than the others to be reliable | High |

### Voting

Give `--algorithm` several detectors, separated by commas, and they vote: an observation is an anomaly when at least `--min-votes` of them flag it. Each detector makes its own mistakes, so asking two of them to agree removes most false alerts. The series are read and prepared once and shared by all the detectors, so this costs the sum of their running times and nothing more.

```bash
./bubblegum.py -a robust-zscore,forecast                         # both must agree
./bubblegum.py -a robust-zscore,forecast,isolation-forest -m 2   # two of three
./bubblegum.py -a robust-zscore,forecast,level-shift             # two voters, level shifts apart
```

| `--min-votes` | Anomaly when |
|---|---|
| `majority` (default) | More than half of the voters flag it. With two voters, both |
| `any` | At least one flags it |
| `all` | All of them flag it |
| a number | At least that many flag it |

The default comes from `voting.min_votes` in the config; `--min-votes` overrides it.

`level-shift` never votes. It looks for sustained changes and never flags single points, so it would always be a vote against. When it is in the list it runs next to the vote and its result goes to a column of its own, `level_shift`; `is_anomaly` is decided by the others.

The scores of different detectors are not comparable, but `score_ratio` is: above 1 means anomaly for every one of them. When voting, `score_ratio` is the N-th highest of the voters' ratios, with N the votes needed, so it is still above 1 exactly when `is_anomaly` is true and it still sorts by severity. `anomaly_score` and `threshold` are left empty, and each detector's own ratio is in `score_ratio_<detector>`.

On five generated sample files (2160 scored rows, 60 injected point anomalies), `robust-zscore,forecast` found all 60 with no false alerts, against 3 false alerts for `forecast` alone, 6 for `autoencoder` alone and 94 for `isolation-forest` alone.

## Tests with real data

The figures above come from generated data, where the anomalies are easy to find. Bubblegum was also run on real series with anomalies labelled by others: six series of the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), with 78 266 observations and 18 labelled anomalies, covering taxi demand in New York, machine and office temperatures, AWS CPU usage and Twitter volume, sampled every 5 minutes, 30 minutes and hour. Every detector ran with its default parameters over the whole of each series.

**[REAL_DATA.md](REAL_DATA.md) has the steps to download the data and repeat the test, the full results and their analysis.**

Each NAB label is a window of time around an event. The table counts the windows in which something was flagged, and the share of the observations outside every window that were flagged too:

| Run | Windows found | Flagged outside the windows |
|---|---|---|
| `robust-zscore` | 18 / 18 | 5.73% |
| `isolation-forest` | 18 / 18 | 12.62% |
| `autoencoder` | 17 / 18 | 2.12% |
| `forecast` | 13 / 18 | 0.46% |
| `robust-zscore,forecast` (both must agree) | 13 / 18 | 0.38% |
| `robust-zscore,forecast,isolation-forest -m 2` | 18 / 18 | 5.44% |
| `robust-zscore,forecast,autoencoder -m 2` | 17 / 18 | 1.32% |
| `robust-zscore,forecast,isolation-forest,autoencoder -m 3` | 17 / 18 | 1.22% |

How each detector behaved:

- **Robust z-score** found everything, and was as noisy as its expected value was poor: 0.1% to 2% flagged outside the windows in series with a clean daily cycle, 12% in the taxi series, where weekends differ from weekdays. Making the expected value weekly for that series brought it down to 5.4%.
- **Isolation Forest** flagged 8% to 21% of the normal observations in every series. On real data it needs `contamination` set by hand, and works better as a voter than alone.
- **Autoencoder** was the best single detector, and the slowest.
- **Forecast** flagged almost nothing outside the windows but missed 5 of them, all slow drifts or changes of level in the temperature and CPU series.
- **Level shift** is not meant to be run over a whole long series: it was active for 20% of the normal observations. Use it with a short `--period`.

How the vote behaved:

- Requiring two detectors to agree gave the most trustworthy alerts, but the vote was only as sensitive as its least sensitive voter: `robust-zscore,forecast` found exactly the windows the forecast found.
- A noisy voter in a "2 of 3" vote brings its noise with it: adding the Isolation Forest recovered every window and nearly all the alerts of the robust z-score alone.
- The best balance came from voters that fail in different ways. `robust-zscore,forecast,autoencoder -m 2` found the same windows as the Autoencoder alone with about 40% fewer alerts.

The data and its labels are the work of the NAB authors: Ahmad, S., Lavin, A., Purdy, S., & Agha, Z. (2017), *Unsupervised real-time anomaly detection for streaming data*, Neurocomputing 262, https://doi.org/10.1016/j.neucom.2017.04.070. The scoring used here is a simple measure of our own, not the NAB score.

## Output files

For each input file `X.csv`:

- `X_anomalies_<run time>.csv`: one row per scored observation (only the requested period)
- `X_summary_<run time>.csv`: one row per series, with the status (`scored` or `skipped`), the reason, whether it has negative values and the number of anomalies (and of rows in a level shift, when `level-shift` runs next to a vote)

`<run time>` is the moment the script started, as `YYYYMMDD_HHMMSS` (for example `X_anomalies_20261218_143210.csv`). All result files of one run share it, and processing a file with the same name again produces new result files instead of overwriting the earlier ones.

### Columns of the anomalies file

| Column | Description |
|---|---|
| `operator`, `country`, `dynamic_series`, `timestamp`, `value` | The key columns, in the order of `input.columns.keys`, then the timestamp and the value. On imputed rows, `value` is the imputed value |
| `imputed` | `True` if the value was missing and was imputed |
| `is_anomaly` | `True` if `anomaly_score > threshold`; when voting, if enough detectors flagged the row |
| `anomaly_score` | Score from the algorithm (higher = more anomalous). Empty when voting |
| `threshold` | Threshold applied to the series. Empty when voting |
| `score_ratio` | `anomaly_score / threshold`. Above 1 is an anomaly; useful for sorting by severity |
| `expected_value` | Seasonal expected value |
| `deviation` | `value - expected_value` |
| `deviation_pct` | Deviation as a percentage of the expected value |
| `direction` | `above`, `below` or `equal` |
| `rolling_mean`, `rolling_std` | Rolling mean and standard deviation of the previous observations |
| `rolling_zscore` | Z-score against the rolling mean |
| `train_median` | Median of the series over the training period |
| `robust_zscore` | Robust z-score of the value against the whole training period (median and MAD), ignoring seasonality. Not the score of the `robust-zscore` detector, which is in `anomaly_score` |
| `votes`, `detectors`, `min_votes` | Only when voting: how many detectors flagged the row, which ones (separated by `\|`), and how many were needed |
| `score_ratio_<detector>` | Only when voting: the `score_ratio` of each detector, with `-` written as `_` (for example `score_ratio_robust_zscore`) |
| `level_shift` | Only when voting with `level-shift` in the list: `True` while the series is in a level shift |
| `forecast`, `forecast_low`, `forecast_high` | Only when `forecast` runs: the predicted value and the band outside which the observation is an anomaly. The band stops at zero unless the series has negative values |
| `algorithm` | Algorithm used; when voting, all of them separated by `\|` |
| `n_train` | Observations used for training |
| `source_file` | Source file |

Typical reading of an anomaly: `value` 12099, `expected_value` 5601, `deviation_pct` +116%, `direction` above, `score_ratio` 1.4.

## Configuration (`config.yaml`)

The file is commented line by line. The sections:

| Section | Contents |
|---|---|
| `input` | File pattern, separator, encoding, decimal separator, key columns and column names, timestamp format, duplicates, frequency |
| `data_quality` | `min_observations` (60), `min_train_observations` (30), `max_missing_ratio`, `missing_values.method` (`interpolate`) |
| `training` | `scope: history` (trains only on the past) or `all` |
| `features` | Isolation Forest features and the expected-value parameters used by every detector (`seasonal_period` and `rolling_window` are `auto` by default) |
| `algorithms.isolation-forest` | `n_estimators`, `contamination`, `max_samples`, `max_features`, `bootstrap`, `random_state` |
| `algorithms.autoencoder` | `window`, `input`, `hidden_layers`, `activation`, training parameters and `threshold` |
| `algorithms.robust-zscore` | `log_transform`, `threshold` |
| `algorithms.level-shift` | `log_transform`, `slack`, `threshold`, `clip`, `cap` |
| `algorithms.forecast` | `quantiles`, `lags`, `calibration_fraction`, `band_floor`, boosting parameters and `threshold` |
| `voting` | `min_votes`, used when several algorithms are given |
| `output` | Suffix, separator, decimal places, `only_anomalies`, `write_summary` |
| `logging` | Level and optional log file |

Any omitted key uses the default value built into the script. If `./config.yaml` does not exist and `--config` is not given, the script runs with the defaults only.

### Most common adjustments

| Goal | What to change |
|---|---|
| Fewer false alerts in general | Make two detectors agree: `-a robust-zscore,forecast` |
| Fewer alerts with Isolation Forest | `contamination: 0.01` (or another fraction) instead of `auto` |
| Fewer alerts with the Autoencoder | Raise `threshold.k` (for example 7) |
| More sensitivity with the Autoencoder | Lower `threshold.k` (for example 4) |
| Fewer alerts with the robust z-score | Raise `robust-zscore.threshold` (for example 5) |
| Catch smaller level shifts | Lower `level-shift.slack` (for example 0.5) |
| Level shifts confirmed by more observations | Raise `level-shift.threshold` |
| Wider forecast band | Raise `forecast.threshold.k` (for example 7) |
| Daily, 15-minute, weekly or monthly data | Nothing: the settings follow the [sampling step](#sampling-step) |
| A weekly cycle on hourly data (needs several weeks of history) | `seasonal_period: 168` |
| A missing row means no activity, and should alert | `missing_values.method: zero` |
| Series identified by other columns | `input.columns.keys: [server, metric]` (any number of columns) |
| A file with a single series | `input.columns.keys: []` |
| Values with a decimal comma | `input.decimal: ","` and `input.separator: ";"` |
| Only the anomalous rows in the output | `output.only_anomalies: true` |

### About missing values

A value is missing when its row is absent from the file or its value is empty. What that means depends on the data, so it is a setting:

- `interpolate` (the default) fills the gap from the neighbouring values. It assumes the gap is a collection failure, and does not create alerts.
- `zero` assumes that no row means no activity, which is often true for traffic and sales. A missing hour in a normally busy series then becomes zero and is almost always flagged as an anomaly.

In both cases the row is in the output with `imputed = True`. The forecast detector does not learn from imputed values.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | All files processed (or no file found) |
| 1 | At least one file went to the error folder |
| 2 | Configuration or parameter error; no file was touched |

## Limitations

- One model per series and per run. Nothing is kept between runs.
- Processing is sequential. On a laptop the Autoencoder and the forecast take about 0.4 s per series and Isolation Forest about 0.3 s, which adds up with thousands of series; the robust z-score and the level shift take a few hundredths of a second.
- The expected value follows one cycle only (the day, for sub-daily data). A weekly pattern, such as busier weekends, looks like a deviation to every detector except the forecast, which learns the day of the week. With several weeks of hourly history, `seasonal_period: 168` makes the expected value weekly.
- Files are read entirely into memory.
- A series with no history before the requested period (for example with `--period all`) trains on the whole series, which makes detection less sensitive.

## License and authors

Bubblegum is licensed under the [Apache License 2.0](LICENSE); see also
[NOTICE](NOTICE) and [AUTHORS](AUTHORS). Source files carry an SPDX header
(`SPDX-License-Identifier: Apache-2.0`).
