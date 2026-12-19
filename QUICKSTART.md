# Quickstart

From zero to the first result in 5 minutes, with generated roaming traffic as the example. Bubblegum works the same way on any other time series: step 8 shows what to change for your own data.

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
chmod +x bubblegum.py generate_sample_data.py   # once, so the scripts can be run as ./script.py
```

On Windows skip the `chmod` and run the scripts as `python bubblegum.py` and `python generate_sample_data.py`.

## 2. Generate sample data

```bash
./generate_sample_data.py
```

It creates:

- `./in/roaming_<timestamp>.csv`: 14 days of hourly data, 19 series, with 12 anomalies injected in the last 24 hours, about 1% of rows removed and 1% of values blank, and one short series (40 observations)
- `./in/roaming_malformed_<timestamp>.csv`: a file that is invalid on purpose
- `./sample_truth.csv`: the list of injected anomalies, for comparison

`<timestamp>` is the moment of generation, as `YYYYMMDD_HHMMSS` (for example `roaming_20261218_143055.csv`), so every run produces new file names. `sample_truth.csv` is rewritten on each run and always describes the most recent file.

## 3. Run

```bash
./bubblegum.py
```

Expected result (the timestamps in the file names will be yours):

```text
INFO    Algorithm: robust-zscore | Period: last 24 observations of each series | Files: 2
INFO    Processing roaming_20261218_143055.csv
INFO      inferred frequency: 0 days 01:00:00
INFO      automatic settings: seasonal_period=24, rolling_window=24
WARNING   skipped TinyRoam / Malta / count: only 40 observations, minimum is 60
INFO      18/19 series scored, 432 rows, 12 anomalies -> out/roaming_20261218_143055_anomalies_20261218_143210.csv
INFO    Processing roaming_malformed_20261218_143055.csv
ERROR     FAILED: missing column(s) ['dynamic_series', 'timestamp', 'value']; ...
INFO    Done: 1 file(s) processed, 1 in error
```

## 4. See what happened

| Folder | Contents |
|---|---|
| `./out` | `roaming_20261218_143055_anomalies_20261218_143210.csv` and `roaming_20261218_143055_summary_20261218_143210.csv` |
| `./processed` | `roaming_20261218_143055.csv` |
| `./error` | `roaming_malformed_20261218_143055.csv` and `roaming_malformed_20261218_143055.csv.error.txt` |
| `./in` | Empty |

The result files end with the time of the run (`_20261218_143210` here), so running again never overwrites earlier results.

Show only the anomalies of the most recent result, from most to least severe:

```bash
python -c "
import glob, os
import pandas as pd
df = pd.read_csv(max(glob.glob('out/*_anomalies_*.csv'), key=os.path.getmtime))
cols = ['operator', 'dynamic_series', 'timestamp', 'value', 'expected_value', 'deviation_pct', 'imputed', 'score_ratio']
print(df[df.is_anomaly].sort_values('score_ratio', ascending=False)[cols].to_string(index=False))
"
```

Compare with the injected anomalies:

```bash
python -c "
import glob, os
import pandas as pd
keys = ['operator', 'country', 'timestamp', 'dynamic_series']
out = pd.read_csv(max(glob.glob('out/*_anomalies_*.csv'), key=os.path.getmtime))
truth = pd.read_csv('sample_truth.csv')
m = truth.merge(out[keys + ['is_anomaly', 'score_ratio']], on=keys, how='left')
print(m[keys + ['anomaly_type', 'is_anomaly', 'score_ratio']].to_string(index=False))
print('Detected:', int(m.is_anomaly.sum()), 'of', len(m))
"
```

## 5. Try the other detectors

The files have already been moved, so generate them again before each run:

```bash
./generate_sample_data.py --no-bad-file
./bubblegum.py -a autoencoder

./generate_sample_data.py --no-bad-file
./bubblegum.py -a isolation-forest

./generate_sample_data.py --no-bad-file
./bubblegum.py -a forecast          # adds forecast, forecast_low and forecast_high to the output
```

The level-shift detector looks for sustained changes, which the default sample data does not have. Ask the generator for some (the last 12 hours of 3 series, moved up or down together) and compare as in step 4:

```bash
./generate_sample_data.py --no-bad-file --level-shifts 3
./bubblegum.py -a level-shift
```

It finds the shifts, listed as `level_shift` in `sample_truth.csv`, three to six hours after each one starts, and leaves the isolated spikes and drops alone.

## 6. Make detectors vote

Give several detectors, separated by commas. An observation is an anomaly only when enough of them agree (by default more than half), which removes most false alerts:

```bash
./generate_sample_data.py --no-bad-file --level-shifts 3
./bubblegum.py -a robust-zscore,forecast,level-shift
```

Here `robust-zscore` and `forecast` both have to flag a row. `level-shift` never votes: its result goes to the `level_shift` column. The output also gets `votes`, `detectors` and one `score_ratio_<detector>` per detector. Use `-m` to change how many votes are needed (`any`, `all`, `majority` or a number).

## 7. Other periods

```bash
./bubblegum.py -P 48                                        # last 48 observations
./bubblegum.py -P "2026-12-17 12:00..2026-12-17 23:00"      # range
./bubblegum.py -P all                                       # the whole series
```

## 8. Use your own data

1. Copy the CSV files to `./in` (create it with `mkdir in` if you did not run the generator; the other folders are created automatically) with the columns `operator,country,dynamic_series,timestamp,value`, in any order. If your series are identified by other columns, list them in `input.columns.keys` in `config.yaml` (any number of them, or `[]` when each file is a single series), and set `input.columns.timestamp` and `input.columns.value` if those names differ too.
2. If the separator is `;` or the decimals use a comma, adjust `input.separator` and `input.decimal`.
3. The data does not have to be hourly: the step between observations is detected, and the seasonal cycle and the windows follow from it (table in the README).
4. Choose how missing values are handled in `data_quality.missing_values.method`: `interpolate` (the default) fills the gaps and does not alert; `zero` treats a missing row as no activity, which will be flagged.
5. Run `./bubblegum.py` and open the `_summary_<run time>.csv` file to see which series were left out and why.

## Generator options

```bash
./generate_sample_data.py --help
./generate_sample_data.py --partners 10 --days 30 --anomalies 25 --seed 99
```
