# Testing with real data

The sample generator produces clean series with anomalies that are easy to find. This guide runs Bubblegum on real series with anomalies labelled by other people, measures every detector and the vote against those labels, and discusses the results.

The data is the **Numenta Anomaly Benchmark (NAB)**, see [Credits](#credits).

- [1. The data](#1-the-data)
- [2. Download](#2-download)
- [3. Configuration](#3-configuration)
- [4. Run the detectors](#4-run-the-detectors)
- [5. Score the results](#5-score-the-results)
- [6. Results](#6-results)
- [7. What the results say](#7-what-the-results-say)
- [8. Tuning one series](#8-tuning-one-series)
- [Credits](#credits)

All the commands are run from the project folder, after the [installation](README.md#installation). Everything is written under `./nab-test`, which can be deleted at the end.

## 1. The data

Six real series from NAB, each a CSV with the columns `timestamp,value`:

| Series | What it is | Step | Rows | Labelled anomalies |
|---|---|---|---|---|
| `nyc_taxi` | Taxi passengers in New York | 30 min | 10 320 | 5 (marathon, Thanksgiving, Christmas, New Year, snow storm) |
| `machine_temperature_system_failure` | Temperature sensor of an industrial machine | 5 min | 22 695 | 4 |
| `ambient_temperature_system_failure` | Office temperature | 1 h | 7 267 | 2 |
| `cpu_utilization_asg_misconfiguration` | CPU of a misconfigured AWS auto-scaling group | 5 min | 18 050 | 1 |
| `ec2_cpu_utilization_5f5533` | CPU of an AWS EC2 instance | 5 min | 4 032 | 2 |
| `Twitter_volume_AAPL` | Tweets mentioning Apple | 5 min | 15 902 | 4 |

That is 78 266 observations and 18 labelled anomalies.

### What a window is

NAB does not label an anomaly as a single observation. Each label is a **window**: a stretch of time, with a start and an end, around the event. Instead of "the anomaly is the observation of 2 November at 14:30", the label says "there is an anomaly somewhere between 30 October at 15:30 and 3 November at 22:30".

The reason is that the exact moment a real anomaly starts is rarely known. The New York marathon changes the number of taxi passengers for many hours, and its effects show before and after the race. The NAB authors mark the centre of the event and open an interval around it, so that a detector that alerts a little early or a little late still counts as right.

The five windows of `nyc_taxi`, as they are in the label file:

| Window | Event |
|---|---|
| 30 Oct 2014 15:30 to 3 Nov 2014 22:30 | New York marathon |
| 25 Nov 2014 12:00 to 29 Nov 2014 19:00 | Thanksgiving |
| 23 Dec 2014 11:30 to 27 Dec 2014 18:30 | Christmas |
| 29 Dec 2014 21:30 to 3 Jan 2015 04:30 | New Year |
| 24 Jan 2015 20:30 to 29 Jan 2015 03:30 | Snow storm |

Each one lasts a little over four days, which is 207 observations of this series. In the other series the windows go from 17 hours to three weeks. Together they cover about 10% of each series; the observations outside every window are the ones NAB considers normal.

## 2. Download

```bash
mkdir -p nab-test/data
B=https://raw.githubusercontent.com/numenta/NAB/master
for f in realKnownCause/nyc_taxi \
         realKnownCause/machine_temperature_system_failure \
         realKnownCause/ambient_temperature_system_failure \
         realKnownCause/cpu_utilization_asg_misconfiguration \
         realAWSCloudwatch/ec2_cpu_utilization_5f5533 \
         realTweets/Twitter_volume_AAPL; do
    curl -sf -o nab-test/data/$(basename $f).csv $B/data/$f.csv
done
curl -sf -o nab-test/combined_windows.json $B/labels/combined_windows.json
```

## 3. Configuration

Two settings differ from the default `config.yaml`:

- `keys: []`, because each file is a single series with no key columns.
- `duplicates: mean`, because the values are measurements, not counts. Two of the files repeat a few timestamps, and adding two temperatures would create anomalies that are not in the data.

```bash
sed -e 's/^    keys: \[operator, country, dynamic_series\]/    keys: []/' \
    -e 's/^  duplicates: sum /  duplicates: mean/' \
    config.yaml > nab-test/config.yaml
```

Nothing else is tuned: the cycle of each series is found from its sampling step, and every detector runs with its default parameters.

## 4. Run the detectors

Bubblegum moves the input files after processing them, so this function copies the data in before each run and keeps the results of each run in a folder of their own, `nab-test/out/<name>`:

```bash
run() {   # run <name> <bubblegum options>
    name=$1; shift
    mkdir -p nab-test/in && cp nab-test/data/*.csv nab-test/in/
    ./bubblegum.py -i nab-test/in -o nab-test/out/$name \
        -p nab-test/processed -e nab-test/error \
        -c nab-test/config.yaml -P all "$@"
}

run robust-zscore    -a robust-zscore
run isolation-forest -a isolation-forest
run autoencoder      -a autoencoder
run forecast         -a forecast
run level-shift      -a level-shift
run vote-2of2        -a robust-zscore,forecast
run vote-2of3-if     -a robust-zscore,forecast,isolation-forest -m 2
run vote-2of3-ae     -a robust-zscore,forecast,autoencoder -m 2
run vote-3of4        -a robust-zscore,forecast,isolation-forest,autoencoder -m 3
```

`-P all` scores every observation, with the detectors fitted on the whole series. Each run takes about 10 seconds on a laptop; the ones with the Autoencoder take about a minute.

## 5. Score the results

The script below measures each run against the [windows](#what-a-window-is) with two numbers:

- `windows_found`: of the labelled windows, in how many the detector flagged at least one observation. `17/18` means that 17 of the 18 labelled anomalies were noticed.
- `outside_pct`: of the observations outside every window, the percentage the detector flagged. It is the approximation to the false alerts.

It is saved as `nab-test/score.py`:

```bash
cat > nab-test/score.py <<'EOF'
import glob, json, os, sys
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
labels = json.load(open(os.path.join(here, "combined_windows.json")))
windows = {os.path.basename(k)[:-4]: v for k, v in labels.items()}

for folder in sys.argv[1:]:
    rows, found, total, outside, normal = [], 0, 0, 0, 0
    for path in sorted(glob.glob(os.path.join(folder, "*_anomalies_*.csv"))):
        name = os.path.basename(path).split("_anomalies_")[0]
        df = pd.read_csv(path, parse_dates=["timestamp"])
        flagged = df["is_anomaly"].astype(bool)
        inside = pd.Series(False, index=df.index)
        hit = 0
        for start, end in windows[name]:
            w = df["timestamp"].between(pd.Timestamp(start), pd.Timestamp(end))
            inside |= w
            hit += int((flagged & w).any())
        out = int((flagged & ~inside).sum())
        rows.append((name, f"{hit}/{len(windows[name])}", out, round(100 * out / (~inside).sum(), 2)))
        found, total = found + hit, total + len(windows[name])
        outside, normal = outside + out, normal + int((~inside).sum())
    rows.append(("TOTAL", f"{found}/{total}", outside, round(100 * outside / normal, 2)))
    print(f"\n== {os.path.basename(os.path.normpath(folder))}")
    print(pd.DataFrame(rows, columns=["series", "windows_found", "flagged_outside", "outside_pct"]).to_string(index=False))
EOF

python nab-test/score.py nab-test/out/*
```

Two things to keep in mind when reading the numbers:

- **A window counts as found with a single flagged observation in it.** The windows are wide, so this is a lenient measure, and it does not tell detectors apart inside a window: one that flags 1 observation and one that flags 200 both count as having found it.
- **An observation flagged outside the windows is not necessarily wrong.** NAB labels the events with a known cause; real series have other odd moments that nobody labelled, and an unusual day with no label shows up as a false alert even when the detector is right. `outside_pct` is an upper bound on the false alerts, and it is most useful to compare detectors with each other.

## 6. Results

Measured with scikit-learn 1.10 and pandas 3.1; other versions may give slightly different numbers.

Totals over the six series (18 windows, 71 184 observations outside them):

| Run | Windows found | Flagged outside the windows | Outside, % |
|---|---|---|---|
| `robust-zscore` | 18 / 18 | 4 081 | 5.73 |
| `isolation-forest` | 18 / 18 | 8 981 | 12.62 |
| `autoencoder` | 17 / 18 | 1 511 | 2.12 |
| `forecast` | 13 / 18 | 330 | 0.46 |
| `level-shift` | 16 / 18 | 14 331 | 20.13 |
| `robust-zscore,forecast` (both) | 13 / 18 | 270 | 0.38 |
| `robust-zscore,forecast,isolation-forest -m 2` | 18 / 18 | 3 870 | 5.44 |
| `robust-zscore,forecast,autoencoder -m 2` | 17 / 18 | 937 | 1.32 |
| `robust-zscore,forecast,isolation-forest,autoencoder -m 3` | 17 / 18 | 869 | 1.22 |

Observations flagged outside the windows, per series, in % of the observations outside the windows:

| Series | `robust-zscore` | `isolation-forest` | `autoencoder` | `forecast` | 3 of 4 vote |
|---|---|---|---|---|---|
| `nyc_taxi` | 12.34 | 17.39 | 1.37 | 0.01 | 0.71 |
| `machine_temperature_system_failure` | 3.04 | 10.52 | 2.43 | 0.04 | 0.29 |
| `ambient_temperature_system_failure` | 1.93 | 17.27 | 0.57 | 0.03 | 0.19 |
| `cpu_utilization_asg_misconfiguration` | 12.13 | 12.62 | 4.02 | 1.02 | 3.49 |
| `ec2_cpu_utilization_5f5533` | 0.11 | 21.18 | 0.03 | 0.00 | 0.03 |
| `Twitter_volume_AAPL` | 1.17 | 8.06 | 1.26 | 1.05 | 1.05 |

Windows missed: the Autoencoder and the 3 of 4 vote miss one of the two in `ambient_temperature`; the forecast misses both of those, two of the four in `machine_temperature` and one of the two in `ec2_cpu_utilization`.

## 7. What the results say

### Each detector

**Robust z-score** finds every window, but how much else it flags depends on how well the expected value fits the series. Where a daily cycle describes the series well (`ec2_cpu`, `Twitter`, `ambient_temperature`) it flags 0.1% to 2% of the normal observations. Where it does not, it is noisy: 12% in `nyc_taxi`, whose weekends differ from weekdays, and 12% in `cpu_utilization_asg`, which changes level several times. Its quality is the quality of the expected value, see [step 8](#8-tuning-one-series).

**Isolation Forest** also finds every window, and flags 8% to 21% of the normal observations in every series. With `contamination: auto` it flags a share of the data whether or not anything happened, which is too much to act on. On real data it needs `contamination` set to the share of anomalies that is expected, and it is better used as one voter among several than alone.

**Autoencoder** is the best single detector on this data: 17 of 18 windows with 2.1% flagged outside. It learns the shape of a normal cycle from the series itself, so it copes with the weekly pattern of the taxis (1.4%) that the robust z-score cannot. It is also the slowest, by a factor of about six.

**Forecast** is the most precise and the least sensitive: almost nothing outside the windows (0.46%, and under 0.05% in four of the six series), but 5 of the 18 windows missed. The misses are all in the temperature and CPU series, where the anomaly is a slow drift or a change of level and not a sudden point. Its band is fitted on the whole series, anomalies included, and is wide enough to contain them. When it flags something, it is worth looking at; when it is silent, that proves little.

**Level shift** is not useful when run over a whole long series like this: it is "in a shift" for 20% of the normal observations. It accumulates every sustained departure from a daily expected value, and real series depart from it for hours at a time (a weekend, a cold week). It is meant for the question "has this series moved to a new level in the last hours?", with a short `--period`, and its `slack` and `threshold` need raising for series like these.

### The vote

**Requiring agreement removes noise, but the vote is only as sensitive as its least sensitive required voter.** `robust-zscore,forecast` with both required flags the least of all runs (0.38%), and finds exactly the 13 windows the forecast finds: the forecast decides everything. It is the right choice when every alert must be trustworthy and a missed slow drift is acceptable.

**Adding a noisy voter with "2 of 3" brings its noise in.** `robust-zscore,forecast,isolation-forest -m 2` finds all 18 windows but flags 5.44%, hardly better than the robust z-score alone (5.73%). The Isolation Forest flags so much that it agrees with almost everything the robust z-score flags, and the forecast is outvoted.

**The best balance comes from voters that fail in different ways.** `robust-zscore,forecast,autoencoder -m 2` finds 17 of 18 windows with 1.32% outside, and the 3 of 4 vote gets 17 of 18 with 1.22%. Both are better than any single detector that finds 17 or more windows: against the Autoencoder alone, the same windows with about 40% fewer alerts. In `nyc_taxi` the vote takes the robust z-score from 12.34% to 0.71% without losing any of the five events.

In short, for data like this:

| Goal | Use |
|---|---|
| Miss nothing, accept many alerts | `robust-zscore`, after fitting the expected value to the series |
| Balance | `robust-zscore,forecast,autoencoder -m 2` |
| Only alerts that can be trusted | `robust-zscore,forecast` |

### Compared with the sample data

On the generated sample data `robust-zscore` alone finds everything with no false alerts. Real data is harder for three reasons seen here: the cycle is not only daily, the series change level over time, and the anomalies are often slow changes instead of single points. The defaults are a starting point; the next step shows how much one setting changes.

## 8. Tuning one series

`nyc_taxi` has a weekly pattern. A week of 30-minute observations is 336, so make the expected value weekly and run the robust z-score again on that series only:

```bash
sed 's/^  seasonal_period: auto /  seasonal_period: 336  /' nab-test/config.yaml > nab-test/weekly.yaml

mkdir -p nab-test/in && cp nab-test/data/nyc_taxi.csv nab-test/in/
./bubblegum.py -i nab-test/in -o nab-test/out/taxi-weekly \
    -p nab-test/processed -e nab-test/error \
    -c nab-test/weekly.yaml -P all -a robust-zscore

python nab-test/score.py nab-test/out/taxi-weekly
```

The five windows are still found, and the observations flagged outside them fall from 12.34% to 5.37%. The same change takes the Isolation Forest from 17.39% to 9.09% on this series.

## Credits

The data and the labels used in this guide are from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), created by Numenta and published under the MIT license. They are downloaded from the NAB repository and are not redistributed with Bubblegum. The authors ask for this publication to be cited when referring to NAB:

> Ahmad, S., Lavin, A., Purdy, S., & Agha, Z. (2017). Unsupervised real-time anomaly detection for streaming data. *Neurocomputing*, 262, 134-147. https://doi.org/10.1016/j.neucom.2017.04.070

The scoring in this guide (windows found and observations flagged outside them) is a simple measure of our own. It is not the NAB score, and these results are not comparable with the NAB scoreboard.
