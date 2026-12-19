#!/usr/bin/env python3
# Copyright 2026 Carlos Rodrigues
# SPDX-License-Identifier: Apache-2.0
"""Generate sample roaming data to test bubblegum.py.

Creates hourly series per (operator, country, dynamic_series) with daily and
weekly seasonality, injects known anomalies in the last 24 hours (and, on request,
sustained level shifts at the end of a few series), removes a few
rows and values to simulate missing data, adds one series that is too short,
and (optionally) one malformed file to exercise the error folder.

The injected anomalies are written to a ground-truth file OUTSIDE the input
folder so you can compare them with the detector output.

File names carry the generation time (roaming_YYYYMMDD_HHMMSS.csv), so running
the generator again never overwrites or repeats an earlier file. The
ground-truth file is rewritten on each run and describes the latest one.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PARTNERS = [
    ("NorthTel", "Norway"), ("IberCom", "Spain"), ("GalliaMobile", "France"),
    ("AlpenNet", "Switzerland"), ("BalticOne", "Estonia"), ("AtlasCell", "Morocco"),
    ("NiloTel", "Egypt"), ("AndesMovil", "Chile"), ("PacificLink", "Malaysia"),
    ("SaharaCom", "Tunisia"),
]
# dynamic_series -> (base level, relative noise)
SERIES = {"count": (400.0, 0.08), "duration": (9000.0, 0.10), "volume": (250000.0, 0.12)}
ANOMALY_TYPES = {"spike": 4.0, "surge": 2.5, "drop": 0.1}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default="./in", help="folder for the generated file(s) (default: ./in)")
    p.add_argument("--truth", default="./sample_truth.csv", help="ground-truth file (default: ./sample_truth.csv)")
    p.add_argument("--partners", type=int, default=6, help="operator/country pairs, max %d (default: 6)" % len(PARTNERS))
    p.add_argument("--days", type=int, default=14, help="days of hourly history (default: 14)")
    p.add_argument("--anomalies", type=int, default=12, help="anomalies injected in the last 24 hours (default: 12)")
    p.add_argument("--level-shifts", type=int, default=0,
                   help="series that get a sustained level shift at the end, to try -a level-shift (default: 0)")
    p.add_argument("--shift-hours", type=int, default=12, help="length of each level shift, in hours (default: 12)")
    p.add_argument("--end", default="2026-12-17 23:00", help="timestamp of the last observation")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-bad-file", action="store_true", help="do not create the malformed file")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    ts = pd.date_range(end=pd.Timestamp(args.end), periods=args.days * 24, freq="h")
    hour, dow = ts.hour.to_numpy(), ts.day_of_week.to_numpy()

    frames = []
    for operator, country in PARTNERS[: max(1, min(args.partners, len(PARTNERS)))]:
        scale = rng.uniform(0.3, 3.0)      # partner size
        peak = rng.integers(11, 20)        # busiest hour differs per partner
        for name, (base, noise) in SERIES.items():
            daily = 1.0 + 0.6 * np.cos(2 * np.pi * (hour - peak) / 24.0)
            weekly = np.where(dow >= 5, 1.25, 1.0)  # more roaming at the weekend
            values = base * scale * daily * weekly * rng.normal(1.0, noise, len(ts))
            frames.append(pd.DataFrame({
                "operator": operator, "country": country, "timestamp": ts,
                "value": np.clip(values, 0, None), "dynamic_series": name,
            }))
    data = pd.concat(frames, ignore_index=True)

    # Inject anomalies in the last 24 hours and keep the ground truth.
    last_day = data.index[data["timestamp"] > ts[-1] - pd.Timedelta(hours=24)]
    chosen = rng.choice(last_day, size=min(args.anomalies, len(last_day)), replace=False)
    truth = data.loc[chosen].copy()
    truth["anomaly_type"] = rng.choice(list(ANOMALY_TYPES), size=len(chosen))
    truth["original_value"] = truth["value"]
    data.loc[chosen, "value"] *= truth["anomaly_type"].map(ANOMALY_TYPES)
    truth["value"] = data.loc[chosen, "value"]

    # Optional sustained level shifts: the last hours of a few series, all moved
    # by the same factor. They go to the ground truth as 'level_shift'.
    shifted = pd.Index([])
    if args.level_shifts > 0:
        keys = ["operator", "country", "dynamic_series"]
        groups = data.groupby(keys).groups
        used = set(map(tuple, data.loc[chosen, keys].to_numpy()))  # series that already got a point anomaly
        clean = [k for k in groups if k not in used]
        pool = clean or list(groups)
        picked = rng.choice(len(pool), size=min(args.level_shifts, len(pool)), replace=False)
        for i in picked:
            rows = groups[pool[i]][-args.shift_hours:]
            extra = data.loc[rows].copy()
            extra["anomaly_type"] = "level_shift"
            extra["original_value"] = extra["value"]
            data.loc[rows, "value"] *= rng.choice([0.5, 1.8])
            extra["value"] = data.loc[rows, "value"]
            truth = pd.concat([truth, extra])
            shifted = shifted.union(rows)

    # Missing data outside the injected anomalies: removed rows and empty values.
    candidates = data.index.difference(chosen).difference(shifted)
    removed = rng.choice(candidates, size=int(0.01 * len(data)), replace=False)
    candidates = candidates.difference(removed)
    blanked = rng.choice(candidates, size=int(0.01 * len(data)), replace=False)
    data.loc[blanked, "value"] = np.nan
    data = data.drop(index=removed)

    # A series below the 60-observation minimum, so you can see it being skipped.
    short_ts = ts[-40:]
    short = pd.DataFrame({
        "operator": "TinyRoam", "country": "Malta", "timestamp": short_ts,
        "value": rng.normal(50, 5, len(short_ts)), "dynamic_series": "count",
    })
    data = pd.concat([data, short], ignore_index=True)

    data["value"] = data["value"].round(2)
    data["timestamp"] = data["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Generation time in the name, so repeated runs never produce the same file name.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"roaming_{stamp}.csv"
    data.to_csv(out_file, index=False)
    print(f"{out_file}: {len(data)} rows, {data.groupby(['operator', 'country', 'dynamic_series']).ngroups} series")

    truth["value"] = truth["value"].round(2)
    truth["original_value"] = truth["original_value"].round(2)
    truth["timestamp"] = truth["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    truth = truth.sort_values(["operator", "country", "dynamic_series", "timestamp"])
    truth_file = Path(args.truth)
    truth_file.parent.mkdir(parents=True, exist_ok=True)
    truth.to_csv(truth_file, index=False)
    print(f"{truth_file}: {len(truth)} injected anomalies (ground truth)")

    if not args.no_bad_file:
        bad = out_dir / f"roaming_malformed_{stamp}.csv"
        bad.write_text("operator,country,date,quantity\nNorthTel,Norway,2026-12-17,100\n", encoding="utf-8")
        print(f"{bad}: malformed on purpose, should end up in the error folder")


if __name__ == "__main__":
    main()
