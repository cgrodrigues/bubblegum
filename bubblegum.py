#!/usr/bin/env python3
# Copyright 2026 Carlos Rodrigues
# SPDX-License-Identifier: Apache-2.0
"""Bubblegum: batch anomaly detection for time series.

Reads CSV files with a timestamp, a value and any number of key columns (by
default operator, country and dynamic_series, as in roaming traffic), builds
one time series per combination of the key columns, and scores a chosen period
with one of five detectors: Isolation Forest, Autoencoder, robust z-score,
level shift (CUSUM) or forecast bands (quantile regression).

Usage:
    ./bubblegum.py [--input ./in] [--processed ./processed]
                   [--error ./error] [--output ./out]
                   [--config ./config.yaml]
                   [--algorithm isolation-forest|autoencoder|
                                robust-zscore|level-shift|forecast]
                   [--min-votes majority|any|all|N]
                   [--period 24]
    ./bubblegum.py --version

Give --algorithm several detectors separated by commas to make them vote: an
observation is then an anomaly when at least --min-votes of them flag it.
"""
from __future__ import annotations

import argparse
import copy
import logging
import shutil
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

__version__ = "0.1.1"

log = logging.getLogger("bubblegum")

ALGORITHMS = ("isolation-forest", "autoencoder", "robust-zscore", "level-shift", "forecast")
MISSING_METHODS = ("zero", "mean", "median", "ffill", "bfill", "interpolate", "drop")

# Used for any key that is absent from the YAML file.
DEFAULT_CONFIG: dict = {
    "input": {
        "file_pattern": "*.csv",
        "separator": ",",
        "encoding": "utf-8",
        "decimal": ".",
        "columns": {
            "keys": ["operator", "country", "dynamic_series"],
            "timestamp": "timestamp",
            "value": "value",
        },
        "timestamp_format": None,
        "dayfirst": False,
        "duplicates": "sum",
        "frequency": "auto",
    },
    "data_quality": {
        "min_observations": 60,
        "min_train_observations": 30,
        "max_missing_ratio": 0.5,
        "missing_values": {"method": "interpolate"},
    },
    "training": {"scope": "history"},
    "features": {
        "value": False,
        "diff": False,
        "rolling_deviation": True,
        "rolling_window": "auto",
        "seasonal_deviation": True,
        "relative_deviation": True,
        "seasonal_period": "auto",
        "seasonal_cycles": 7,
        "hour_of_day": False,
        "day_of_week": False,
    },
    "algorithms": {
        "isolation-forest": {
            "n_estimators": 200,
            "contamination": "auto",
            "max_samples": "auto",
            "max_features": 1.0,
            "bootstrap": False,
            "random_state": 42,
        },
        "autoencoder": {
            "window": "auto",
            "input": "deviation",
            "log_transform": True,
            "clip": 10.0,
            "hidden_layers": [16, 4, 16],
            "activation": "tanh",
            "solver": "adam",
            "learning_rate_init": 0.001,
            "alpha": 0.0001,
            "max_iter": 500,
            "tol": 0.0001,
            "random_state": 42,
            "threshold": {
                "method": "mad",
                "k": 5.0,
                "quantile": 0.99,
                "margin": 1.0,
            },
        },
        "robust-zscore": {
            "log_transform": True,
            "threshold": 3.5,
        },
        "level-shift": {
            "log_transform": True,
            "slack": 1.0,
            "threshold": 10.0,
            "clip": 4.0,
            "cap": 2.0,
        },
        "forecast": {
            "log_transform": True,
            "quantiles": [0.1, 0.9],
            "lags": "auto",
            "calibration_fraction": 0.3,
            "band_floor": 1.0,
            "max_iter": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_leaf": 10,
            "random_state": 42,
            "threshold": {"k": 5.0, "margin": 1.0},
        },
    },
    "voting": {"min_votes": "majority"},
    "output": {
        "suffix": "_anomalies",
        "separator": ",",
        "decimals": 4,
        "only_anomalies": False,
        "write_summary": True,
    },
    "logging": {"level": "INFO", "file": None},
}


# --------------------------------------------------------------------------
# Configuration and CLI
# --------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def normalise_columns(cfg: dict, user_cols: dict) -> None:
    """Turn input.columns into a clean list of key columns plus timestamp and value."""
    cols = cfg["input"]["columns"]
    # Older configuration files named the keys one by one.
    legacy = [user_cols[k] for k in ("operator", "country", "series") if user_cols.get(k)]
    if legacy and "keys" not in user_cols:
        print("[warn] input.columns.operator/country/series are deprecated, use input.columns.keys: "
              f"{legacy}", file=sys.stderr)
        cols["keys"] = legacy
    for old in ("operator", "country", "series"):
        cols.pop(old, None)
    keys = cols.get("keys") or []
    cols["keys"] = [str(k).strip() for k in ([keys] if isinstance(keys, str) else keys)]
    names = [n.lower() for n in cols["keys"] + [str(cols["timestamp"]), str(cols["value"])]]
    if len(set(names)) != len(names) or "" in names:
        raise ValueError("input.columns: keys, timestamp and value must be different, non-empty column names")


def key_columns(cfg: dict) -> tuple[list[str], list[str]]:
    """Internal and configured names of the columns that identify a series."""
    names = cfg["input"]["columns"]["keys"]
    return [f"key_{i}" for i in range(len(names))], names


def load_config(path: Path, explicit: bool) -> dict:
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Config file not found: {path}")
        print(f"[warn] {path} not found, using built-in defaults", file=sys.stderr)
        return copy.deepcopy(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as fh:
        user_cfg = yaml.safe_load(fh) or {}
    if not isinstance(user_cfg, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    cfg = deep_merge(DEFAULT_CONFIG, user_cfg)
    normalise_columns(cfg, (user_cfg.get("input") or {}).get("columns") or {})
    method = cfg["data_quality"]["missing_values"]["method"]
    if method not in MISSING_METHODS:
        raise ValueError(f"missing_values.method '{method}' invalid, use one of {MISSING_METHODS}")
    if cfg["training"]["scope"] not in ("history", "all"):
        raise ValueError("training.scope must be 'history' or 'all'")
    return cfg


@dataclass
class Period:
    """Which observations of each series get scored."""

    mode: str  # "last" | "all" | "range"
    last_n: int = 24
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None

    @classmethod
    def parse(cls, text: str) -> "Period":
        raw = str(text).strip()
        low = raw.lower()
        if low == "all":
            return cls("all")
        if low.startswith("last:"):
            low = low[5:]
        if low.isdigit():
            n = int(low)
            if n <= 0:
                raise ValueError("--period must be a positive number of observations")
            return cls("last", last_n=n)
        if ".." in raw:
            left, right = (part.strip() for part in raw.split("..", 1))
            start = pd.to_datetime(left) if left else None
            end = pd.to_datetime(right) if right else None
            if start is None and end is None:
                raise ValueError("--period range needs at least a start or an end")
            if start is not None and end is not None and start > end:
                raise ValueError("--period range start is after its end")
            return cls("range", start=start, end=end)
        raise ValueError(
            f"Invalid --period '{text}'. Use N (last N observations), 'all', "
            "or 'START..END' (for example 2026-12-01..2026-12-02T23:00)"
        )

    def mask(self, ts: pd.Series) -> np.ndarray:
        n = len(ts)
        if self.mode == "all":
            return np.ones(n, dtype=bool)
        if self.mode == "last":
            m = np.zeros(n, dtype=bool)
            m[max(0, n - self.last_n):] = True
            return m
        m = np.ones(n, dtype=bool)
        if self.start is not None:
            m &= (ts >= self.start).to_numpy()
        if self.end is not None:
            m &= (ts <= self.end).to_numpy()
        return m

    def __str__(self) -> str:
        if self.mode == "all":
            return "all observations"
        if self.mode == "last":
            return f"last {self.last_n} observations of each series"
        return f"{self.start or 'start'} .. {self.end or 'end'}"


@dataclass
class Detection:
    """Which detectors run and, when there are several, how they vote."""

    algorithms: list[str]   # everything that runs, in the order given
    voters: list[str]       # the detectors whose flags are counted
    min_votes: int = 1      # votes needed for an anomaly
    level_shift: bool = False  # level-shift runs next to the vote and is reported apart

    @property
    def voting(self) -> bool:
        return len(self.algorithms) > 1

    @classmethod
    def parse(cls, text: str, min_votes) -> "Detection":
        names = list(dict.fromkeys(part.strip().lower() for part in str(text).split(",") if part.strip()))
        unknown = [n for n in names if n not in ALGORITHMS]
        if unknown or not names:
            raise ValueError(f"Invalid --algorithm '{text}'. Use one or more of {', '.join(ALGORITHMS)}, "
                             "separated by commas")
        if len(names) == 1:
            return cls(names, names)
        # level-shift looks for something else (sustained moves, never single
        # points), so in a vote it would always be a vote against.
        voters = [n for n in names if n != "level-shift"]
        raw = str(min_votes).strip().lower()
        if raw == "majority":
            needed = len(voters) // 2 + 1
        elif raw == "any":
            needed = 1
        elif raw == "all":
            needed = len(voters)
        elif raw.isdigit() and 1 <= int(raw) <= len(voters):
            needed = int(raw)
        else:
            raise ValueError(f"Invalid min_votes '{min_votes}'. Use 'majority', 'any', 'all' or a number "
                             f"from 1 to {len(voters)} (level-shift does not vote)")
        return cls(names, voters, needed, "level-shift" in names)

    def __str__(self) -> str:
        if not self.voting:
            return self.algorithms[0]
        text = f"{', '.join(self.voters)} (anomaly with {self.min_votes} of {len(self.voters)} votes)"
        return text + (" + level-shift (reported apart)" if self.level_shift else "")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bubblegum: anomaly detection on time series (batch, file based).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-i", "--input", default="./in", help="folder with the files to process")
    p.add_argument("-p", "--processed", default="./processed", help="folder for files processed successfully")
    p.add_argument("-e", "--error", default="./error", help="folder for files that failed")
    p.add_argument("-o", "--output", default="./out", help="folder for the result files")
    p.add_argument("-c", "--config", default=None, help="YAML configuration file (default: ./config.yaml)")
    p.add_argument(
        "-a", "--algorithm", default="robust-zscore",
        help="detection algorithm: " + ", ".join(ALGORITHMS) + ". Several, separated by commas, "
             "make them vote (level-shift never votes; it is reported in its own column)",
    )
    p.add_argument(
        "-m", "--min-votes", default=None,
        help="with several algorithms, how many must flag an observation: 'majority', 'any', 'all' "
             "or a number (default: voting.min_votes in the configuration, 'majority')",
    )
    p.add_argument(
        "-P", "--period", default="24",
        help="period to score: N = last N observations of each series, 'all', "
             "or 'START..END' with timestamps (either side may be empty)",
    )
    p.add_argument("-V", "--version", action="version", version=f"bubblegum {__version__}")
    return p.parse_args(argv)


def setup_logging(cfg: dict) -> None:
    level = getattr(logging, str(cfg["logging"]["level"]).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if cfg["logging"].get("file"):
        log_path = Path(cfg["logging"]["file"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(message)s", handlers=handlers, force=True)


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def read_input(path: Path, cfg: dict) -> pd.DataFrame:
    """Read one file and return columns: key_0 .. key_n, ts, value."""
    icfg = cfg["input"]
    internal, names = key_columns(cfg)
    raw = pd.read_csv(path, sep=icfg["separator"], encoding=icfg["encoding"], dtype=str, skipinitialspace=True)
    if raw.empty:
        raise ValueError("file has no data rows")

    # Case-insensitive header match, so "timestamp" and "Timestamp" both work.
    found = {str(c).strip().lower(): c for c in raw.columns}
    wanted = list(zip(internal, names)) + [("timestamp", icfg["columns"]["timestamp"]), ("value", icfg["columns"]["value"])]
    rename, missing = {}, []
    for target, name in wanted:
        actual = found.get(str(name).strip().lower())
        if actual is None:
            missing.append(name)
        else:
            rename[actual] = target
    if missing:
        raise ValueError(f"missing column(s) {missing}; found {list(raw.columns)}")
    df = raw[list(rename)].rename(columns=rename)

    for col in internal:
        df[col] = df[col].str.strip()
    df["ts"] = pd.to_datetime(
        df["timestamp"].str.strip(), format=icfg["timestamp_format"], dayfirst=bool(icfg["dayfirst"]), errors="coerce",
    )
    values = df["value"].str.strip()
    if icfg["decimal"] != ".":
        values = values.str.replace(".", "", regex=False).str.replace(icfg["decimal"], ".", regex=False)
    df["value"] = pd.to_numeric(values, errors="coerce")

    bad = df["ts"].isna()
    if internal:
        bad |= df[internal].isna().any(axis=1) | (df[internal] == "").any(axis=1)
    if bad.all():
        raise ValueError(f"no row has a valid timestamp and non-empty key columns {names}")
    if bad.any():
        log.warning("  %d row(s) dropped: invalid timestamp or empty key", int(bad.sum()))
    df = df.loc[~bad, internal + ["ts", "value"]]

    # Several rows for the same series and timestamp are collapsed into one.
    keys = internal + ["ts"]
    if df.duplicated(keys).any():
        how = icfg["duplicates"]
        log.warning("  duplicated timestamps found, aggregating with '%s'", how)
        grouped = df.groupby(keys, sort=False)["value"]
        if how == "sum":
            df = grouped.sum(min_count=1).reset_index()
        elif how in ("mean", "last", "first"):
            df = getattr(grouped, how)().reset_index()
        else:
            raise ValueError(f"input.duplicates '{how}' invalid (sum, mean, last, first)")
    return df.sort_values(keys).reset_index(drop=True)


def resolve_frequency(df: pd.DataFrame, cfg: dict):
    """Return the sampling step used to detect missing timestamps, or None."""
    freq = cfg["input"]["frequency"]
    if freq is None or str(freq).lower() in ("none", "null", ""):
        return None
    if str(freq).lower() != "auto":
        return pd.tseries.frequencies.to_offset(freq)
    internal, _ = key_columns(cfg)
    diffs = (df.groupby(internal)["ts"] if internal else df["ts"]).diff().dropna()
    diffs = diffs[diffs > pd.Timedelta(0)]
    if diffs.empty:
        return None
    step = diffs.mode().iloc[0]
    log.info("  inferred frequency: %s", step)
    return step


def resolve_auto(cfg: dict, freq, detection: "Detection") -> dict:
    """Give a number to every 'auto' setting that depends on the sampling step.

    The seasonal cycle, the windows and the forecast lags are counted in
    observations, so the right values for hourly data are wrong for daily data.
    """
    step = None
    if freq is not None:
        if isinstance(freq, pd.Timedelta):
            step = freq
        else:  # an offset such as "h" or "D": measure one step of it
            pair = pd.date_range("2001-01-01", periods=2, freq=freq)
            step = pair[1] - pair[0]
    day = pd.Timedelta(days=1)
    if step is None:      # unknown or irregular step: the hourly values
        period, rolling, window, lags = 24, 24, 24, [24, 48, 168]
    elif step < 0.9 * day:   # sub-daily: the cycle is the day
        period = max(int(round(day / step)), 2)
        rolling, window, lags = period, min(period, 48), [period, 2 * period, 7 * period]
    elif step <= 1.1 * day:  # daily: the cycle is the week
        period, rolling, window, lags = 7, 7, 14, [7, 14]
    elif 6 * day <= step <= 8 * day:    # weekly: the cycle is the year
        period, rolling, window, lags = 52, 8, 8, [52]
    elif 27 * day <= step <= 32 * day:  # monthly: the cycle is the year
        period, rolling, window, lags = 12, 6, 6, [12]
    else:                 # anything else: no seasonal cycle is assumed
        period, rolling, window, lags = 0, 8, 8, []

    def is_auto(value) -> bool:
        return isinstance(value, str) and value.strip().lower() == "auto"

    out = copy.deepcopy(cfg)
    chosen = []
    for section, key, value, used in (
        (out["features"], "seasonal_period", period, True),
        (out["features"], "rolling_window", rolling, True),
        (out["algorithms"]["autoencoder"], "window", window, "autoencoder" in detection.algorithms),
        (out["algorithms"]["forecast"], "lags", lags, "forecast" in detection.algorithms),
    ):
        if is_auto(section[key]):
            section[key] = value
            if used:
                chosen.append(f"{key}={value}")
    if chosen:
        log.info("  automatic settings: %s", ", ".join(chosen))
    return out


# --------------------------------------------------------------------------
# Series preparation and features
# --------------------------------------------------------------------------
def prepare_series(g: pd.DataFrame, freq, cfg: dict) -> tuple[pd.DataFrame | None, dict]:
    """Regularise the series and treat missing values. Returns (frame, info)."""
    dq = cfg["data_quality"]
    method = dq["missing_values"]["method"]
    s = g.set_index("ts")["value"].sort_index()

    if freq is not None and method != "drop" and len(s) > 1:
        full = pd.date_range(s.index.min(), s.index.max(), freq=freq)
        # Only regularise if the data really sits on that grid.
        if s.index.isin(full).all():
            s = s.reindex(full)

    n_total = len(s)
    negative = bool((s < 0).any())
    missing = s.isna()
    n_missing = int(missing.sum())
    info = {"n_obs": n_total, "n_missing": n_missing, "negative_values": negative}

    if n_total and n_missing / n_total > float(dq["max_missing_ratio"]):
        info["reason"] = f"missing ratio {n_missing / n_total:.0%} above max_missing_ratio"
        return None, info

    if method == "drop":
        s = s.dropna()
        missing = pd.Series(False, index=s.index)
    elif method == "zero":
        s = s.fillna(0.0)
    elif method == "mean":
        s = s.fillna(s.mean())
    elif method == "median":
        s = s.fillna(s.median())
    elif method == "ffill":
        s = s.ffill().bfill()
    elif method == "bfill":
        s = s.bfill().ffill()
    elif method == "interpolate":
        s = s.interpolate(method="linear", limit_direction="both")
    s = s.fillna(0.0)  # series with no observed value at all

    info["n_obs"] = len(s)
    if len(s) < int(dq["min_observations"]):
        info["reason"] = f"only {len(s)} observations, minimum is {dq['min_observations']}"
        return None, info

    out = pd.DataFrame({"ts": s.index, "value": s.to_numpy(dtype=float), "imputed": missing.to_numpy()})
    return out.reset_index(drop=True), info


def build_features(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (model features, explanatory columns) aligned with df."""
    f = cfg["features"]
    v = df["value"]
    prev = v.shift(1)

    window = max(int(f["rolling_window"]), 2)
    roll_mean = prev.rolling(window, min_periods=1).mean().fillna(v)
    roll_std = prev.rolling(window, min_periods=2).std().fillna(0.0)

    # Expected value: median of the same slot in previous cycles (same hour on
    # previous days for hourly data). Falls back to the rolling mean.
    period = int(f.get("seasonal_period") or 0)
    cycles = max(int(f.get("seasonal_cycles") or 1), 1)
    if period > 0:
        lags = pd.concat([v.shift(period * k) for k in range(1, cycles + 1)], axis=1)
        expected = lags.median(axis=1).fillna(roll_mean)
    else:
        expected = roll_mean

    feats = pd.DataFrame(index=df.index)
    if f.get("value", False):
        feats["value"] = v
    if f.get("diff", False):
        feats["diff"] = (v - prev).fillna(0.0)
    if f.get("rolling_deviation", True):
        feats["rolling_dev"] = v - roll_mean
    if f.get("seasonal_deviation", True) and period > 0:
        feats["seasonal_dev"] = v - expected
    if f.get("relative_deviation", True) and not (v < 0).any():  # a log ratio needs non-negative values
        # log ratio to the expected value: scale free, so a drop at a quiet
        # hour weighs as much as the same relative drop at the peak
        feats["relative_dev"] = np.log1p(v.clip(lower=0)) - np.log1p(expected.clip(lower=0))
    if f.get("hour_of_day", False):
        hour = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
        feats["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        feats["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    if f.get("day_of_week", False):
        dow = df["ts"].dt.day_of_week
        feats["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        feats["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    if feats.empty:
        feats["value"] = v

    deviation = v - expected
    with np.errstate(divide="ignore", invalid="ignore"):
        dev_pct = np.where(expected.abs() > 0, deviation / expected.abs() * 100.0, np.nan)
        zscore = np.where(roll_std > 0, (v - roll_mean) / roll_std, 0.0)
    explain = pd.DataFrame({
        "expected_value": expected,
        "deviation": deviation,
        "deviation_pct": dev_pct,
        "direction": np.select([deviation > 0, deviation < 0], ["above", "below"], default="equal"),
        "rolling_mean": roll_mean,
        "rolling_std": roll_std,
        "rolling_zscore": zscore,
    })
    return feats, explain


def use_log(df: pd.DataFrame, params: dict) -> bool:
    """Whether a detector works in log(1 + value) for this series.

    The log turns deviations into ratios, which suits counts and volumes, but it
    is not defined below zero: a series with negative values is always handled
    in its own units, whatever the configuration says.
    """
    return bool(params.get("log_transform", True)) and not bool((df["value"] < 0).any())


# --------------------------------------------------------------------------
# Detectors. Each returns (scores, threshold, extra): a row is an anomaly when
# score > threshold, and a higher score always means "more anomalous". `extra`
# maps column names to per-row values that are added to the output file.
# --------------------------------------------------------------------------
def detect_isolation_forest(df, feats, expected_value, train_mask, score_mask, params: dict):
    """Isolation Forest over the engineered features (section 'features')."""
    scaler = StandardScaler().fit(feats[train_mask].to_numpy())
    model = IsolationForest(
        n_estimators=int(params["n_estimators"]),
        contamination=params["contamination"],
        max_samples=params["max_samples"],
        max_features=params["max_features"],
        bootstrap=bool(params["bootstrap"]),
        random_state=params["random_state"],
    )
    model.fit(scaler.transform(feats[train_mask].to_numpy()))
    scores = -model.score_samples(scaler.transform(feats[score_mask].to_numpy()))
    return scores, float(-model.offset_), {}


def detect_autoencoder(df, feats, expected_value, train_mask, score_mask, params: dict):
    """Dense autoencoder over sliding windows of the series.

    Each row is represented by the window of its last `window` values. The
    network learns the normal shape of those windows; the score of a row is the
    reconstruction error of its own (most recent) value, in robust standard
    deviations of the training data.
    """
    log_transform = use_log(df, params)
    v = df["value"].to_numpy(dtype=float)
    if log_transform:
        v = np.log1p(v)
    if params.get("input", "deviation") == "deviation":
        # deseasonalised input: distance to the expected value of each observation
        expected = expected_value.to_numpy(dtype=float)
        v = v - (np.log1p(np.clip(expected, 0, None)) if log_transform else expected)
    # Robust scaling and clipping, so that anomalies and imputed zeros already
    # present in the training data do not distort the scale.
    center = np.median(v[train_mask])
    spread = 1.4826 * np.median(np.abs(v[train_mask] - center))
    if spread <= 0:
        spread = v[train_mask].std() or 1.0
    clip = float(params.get("clip", 10.0))
    z = np.clip((v - center) / spread, -clip, clip)

    n_train = int(train_mask.sum())
    window = max(2, min(int(params["window"]), n_train // 3))
    padded = np.concatenate([np.full(window - 1, z[0]), z])  # edge padding for the first rows
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)  # row i ends at observation i

    fit_mask = train_mask.copy()
    fit_mask[: window - 1] = False  # leave padded windows out of training when possible
    if fit_mask.sum() < max(10, n_train // 2):
        fit_mask = train_mask

    model = MLPRegressor(
        hidden_layer_sizes=tuple(int(h) for h in params["hidden_layers"]),
        activation=params["activation"],
        solver=params["solver"],
        learning_rate_init=float(params["learning_rate_init"]),
        alpha=float(params["alpha"]),
        max_iter=int(params["max_iter"]),
        tol=float(params["tol"]),
        random_state=params["random_state"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(windows[fit_mask], windows[fit_mask])

    def errors(x: np.ndarray) -> np.ndarray:
        recon = model.predict(x).reshape(x.shape)
        return np.abs(x[:, -1] - recon[:, -1])

    train_err = errors(windows[fit_mask])
    th = params["threshold"]
    method = th["method"]
    if method == "mad":  # robust to anomalies already present in the training data
        med = np.median(train_err)
        threshold = med + float(th["k"]) * 1.4826 * np.median(np.abs(train_err - med))
    elif method == "sigma":
        threshold = train_err.mean() + float(th["k"]) * train_err.std()
    elif method == "quantile":
        threshold = np.quantile(train_err, float(th["quantile"]))
    else:
        raise ValueError("autoencoder.threshold.method must be 'mad', 'sigma' or 'quantile'")
    threshold = max(float(threshold) * float(th.get("margin", 1.0)), 1e-9)
    return errors(windows[score_mask]), threshold, {}


def seasonal_residual(df, expected_value, train_mask, log_transform: bool) -> np.ndarray:
    """Deviation from the expected value, in robust standard deviations of the training data."""
    v = df["value"].to_numpy(dtype=float)
    expected = expected_value.to_numpy(dtype=float)
    # In log space the residual is a ratio, so it does not depend on the scale
    # of the series or on how busy the hour is.
    r = np.log1p(np.clip(v, 0, None)) - np.log1p(np.clip(expected, 0, None)) if log_transform else v - expected
    center = np.median(r[train_mask])
    spread = 1.4826 * np.median(np.abs(r[train_mask] - center))
    if spread <= 0:
        spread = r[train_mask].std() or 1.0
    return (r - center) / spread


def detect_robust_zscore(df, feats, expected_value, train_mask, score_mask, params: dict):
    """Robust z-score of the deviation from the seasonal expected value.

    The score is how many robust standard deviations (median and MAD of the
    training data) an observation is away from what was expected for its slot.
    """
    z = seasonal_residual(df, expected_value, train_mask, use_log(df, params))
    return np.abs(z[score_mask]), float(params["threshold"]), {}


def detect_level_shift(df, feats, expected_value, train_mask, score_mask, params: dict):
    """Two-sided CUSUM over the seasonal residual, to find sustained shifts.

    Each observation adds its residual minus a slack to a running sum, which
    only grows while the series stays on the same side of its expected value.
    Residuals are clipped, so one extreme value cannot trigger it alone, and
    the sum is capped, so it clears soon after the series returns to normal.
    """
    z = seasonal_residual(df, expected_value, train_mask, use_log(df, params))
    clip, slack = float(params["clip"]), float(params["slack"])
    threshold = float(params["threshold"])
    cap = threshold * float(params.get("cap", 2.0))
    z = np.clip(z, -clip, clip)
    scores = np.empty(len(z))
    up = down = 0.0
    for i, zi in enumerate(z):  # runs over the whole series, so a shift that started before the period is seen
        up = min(max(0.0, up + zi - slack), cap)
        down = min(max(0.0, down - zi - slack), cap)
        scores[i] = max(up, down)
    return scores[score_mask], threshold, {}


def detect_forecast(df, feats, expected_value, train_mask, score_mask, params: dict):
    """Forecast with an expected band, from gradient-boosted quantile regression.

    Two models predict a low and a high quantile of each observation from the
    time of day, the day of the week, the seasonal expected value and the
    values one or more cycles back. The score is the distance to the middle of
    that band in half-widths; the threshold is calibrated on the most recent
    part of the training data, which the first fit does not see.
    """
    log_transform = use_log(df, params)
    negative = bool((df["value"] < 0).any())
    fwd = (lambda a: np.log1p(np.clip(a, 0, None))) if log_transform else (lambda a: a)
    inv = np.expm1 if log_transform else (lambda a: a)
    y = pd.Series(fwd(df["value"].to_numpy(dtype=float)))
    x = pd.DataFrame({
        "hour": (df["ts"].dt.hour + df["ts"].dt.minute / 60.0).to_numpy(),
        "dow": df["ts"].dt.day_of_week.to_numpy(),
        "expected": fwd(expected_value.to_numpy(dtype=float)),
    })
    # Only values at least one lag back are used, never the previous
    # observation, so an anomaly does not drag its own forecast along.
    for lag in params.get("lags") or []:
        x[f"lag_{int(lag)}"] = y.shift(int(lag)).to_numpy()  # NaN at the start is handled by the model
    x, y = x.to_numpy(), y.to_numpy()
    q_low, q_high = sorted(float(q) for q in params["quantiles"])

    def fit(rows: np.ndarray) -> list:
        return [HistGradientBoostingRegressor(
            loss="quantile", quantile=q,
            max_iter=int(params["max_iter"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=params["random_state"],
        ).fit(x[rows], y[rows]) for q in (q_low, q_high)]

    def band(models: list, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b = (m.predict(x[rows]) for m in models)
        low, high = np.minimum(a, b), np.maximum(a, b)  # the two quantiles may cross
        return (low + high) / 2.0, (high - low) / 2.0

    # Imputed values are made up, so the band is not learned from them
    # (unless too little would be left).
    train = np.flatnonzero(train_mask & ~df["imputed"].to_numpy(dtype=bool))
    if len(train) < max(20, int(train_mask.sum()) // 2):
        train = np.flatnonzero(train_mask)
    n_cal = min(max(int(len(train) * float(params["calibration_fraction"])), 5), len(train) // 2)
    fit_rows, cal_rows = train[:-n_cal], train[-n_cal:]
    center, half = band(fit(fit_rows), cal_rows)
    # A band much narrower than usual is mostly estimation noise, and would flag ordinary values.
    floor = max(float(np.median(half)) * float(params.get("band_floor", 1.0)), 1e-6)
    cal_scores = np.abs(y[cal_rows] - center) / np.maximum(half, floor)
    th = params["threshold"]
    med = np.median(cal_scores)
    threshold = med + float(th["k"]) * 1.4826 * np.median(np.abs(cal_scores - med))
    threshold = max(float(threshold) * float(th.get("margin", 1.0)), 1.0)  # never narrower than the quantile band

    rows = np.flatnonzero(score_mask)
    center, half = band(fit(train), rows)  # refit on all the training data for the final forecast
    half = np.maximum(half, floor)
    scores = np.abs(y[rows] - center) / half
    low = inv(center - threshold * half)
    extra = {
        "forecast": inv(center),
        "forecast_low": low if negative else np.clip(low, 0, None),  # no band below zero for a series that never is
        "forecast_high": inv(center + threshold * half),
    }
    return scores, threshold, extra


DETECTORS = {
    "isolation-forest": detect_isolation_forest,
    "autoencoder": detect_autoencoder,
    "robust-zscore": detect_robust_zscore,
    "level-shift": detect_level_shift,
    "forecast": detect_forecast,
}


def score_series(df: pd.DataFrame, cfg: dict, detection: Detection, period: Period) -> tuple[pd.DataFrame | None, dict]:
    score_mask = period.mask(df["ts"])
    if not score_mask.any():
        return None, {"reason": "no observations inside the requested period"}

    if cfg["training"]["scope"] == "history" and not score_mask.all():
        first_scored = df.loc[score_mask, "ts"].iloc[0]
        train_mask = (df["ts"] < first_scored).to_numpy()
    else:
        train_mask = np.ones(len(df), dtype=bool)  # scope 'all', or nothing left out as history
    n_train = int(train_mask.sum())
    min_train = int(cfg["data_quality"]["min_train_observations"])
    if n_train < min_train:
        return None, {"reason": f"only {n_train} training observations before the period, minimum is {min_train}"}

    # The preparation, the features and the expected value are shared by all the detectors.
    feats, explain = build_features(df, cfg)
    flags, ratios, extra = {}, {}, {}
    for name in detection.algorithms:
        scores, threshold, cols = DETECTORS[name](
            df, feats, explain["expected_value"], train_mask, score_mask, cfg["algorithms"][name])
        flags[name] = scores > threshold
        ratios[name] = scores / threshold if threshold > 0 else np.full(len(scores), np.nan)
        extra.update(cols)  # detector-specific columns, such as the forecast band

    train_values = df.loc[train_mask, "value"]
    median = float(train_values.median())
    mad = float((train_values - median).abs().median()) * 1.4826

    out = df.loc[score_mask, ["ts", "value", "imputed"]].copy()
    info = {"n_train": n_train, "n_scored": len(out)}
    if not detection.voting:
        out["is_anomaly"] = flags[name]
        out["anomaly_score"] = scores
        out["threshold"] = threshold
        out["score_ratio"] = ratios[name]
    else:
        voted = np.column_stack([flags[n] for n in detection.voters])
        votes = voted.sum(axis=1)
        # Scores of different detectors are not comparable, but score / threshold
        # is: above 1 is an anomaly for each of them. The N-th highest ratio, with
        # N = min_votes, is above 1 exactly when at least N detectors flag the row.
        ranked = np.sort(np.nan_to_num(np.column_stack([ratios[n] for n in detection.voters]), nan=0.0), axis=1)
        out["is_anomaly"] = votes >= detection.min_votes
        out["anomaly_score"] = np.nan  # no single score or threshold when several detectors vote
        out["threshold"] = np.nan
        out["score_ratio"] = ranked[:, -detection.min_votes]
        out["votes"] = votes
        out["detectors"] = ["|".join(n for n, hit in zip(detection.voters, row) if hit) for row in voted]
        if detection.level_shift:
            out["level_shift"] = flags["level-shift"]
            info["n_level_shift"] = int(flags["level-shift"].sum())
        for n in detection.algorithms:
            out["score_ratio_" + n.replace("-", "_")] = ratios[n]
    out = pd.concat([out, explain[score_mask]], axis=1)
    for col, values in extra.items():
        out[col] = values
    out["train_median"] = median
    out["robust_zscore"] = (out["value"] - median) / mad if mad > 0 else 0.0
    out["algorithm"] = "|".join(detection.algorithms)
    if detection.voting:
        out["min_votes"] = detection.min_votes
    out["n_train"] = n_train
    info["n_anomalies"] = int(out["is_anomaly"].sum())
    return out, info


# --------------------------------------------------------------------------
# File orchestration
# --------------------------------------------------------------------------
def process_file(path: Path, cfg: dict, detection: Detection, period: Period, out_dir: Path, run_stamp: str) -> dict:
    df = read_input(path, cfg)
    freq = resolve_frequency(df, cfg)
    cfg = resolve_auto(cfg, freq, detection)
    cols = cfg["input"]["columns"]
    internal, names = key_columns(cfg)
    results, summary = [], []

    # One series per combination of the key columns; with no keys, the whole file is one series.
    groups = df.groupby(internal, sort=True) if internal else [((), df)]
    for key, g in groups:
        label = " / ".join(str(k) for k in key) or "(single series)"
        row = {**dict(zip(names, key)),
               "status": "skipped", "reason": "", "n_obs": len(g), "n_missing": 0, "negative_values": False,
               "n_train": 0, "n_scored": 0, "n_anomalies": 0}
        if detection.level_shift:
            row["n_level_shift"] = 0
        prepared, info = prepare_series(g, freq, cfg)
        row.update(info)
        if prepared is not None:
            scored, info = score_series(prepared, cfg, detection, period)
            row.update(info)
            if scored is not None:
                row["status"] = "scored"
                for pos, (col, val) in enumerate(zip(internal, key)):
                    scored.insert(pos, col, val)
                results.append(scored)
        if row["status"] == "skipped":
            log.warning("  skipped %s: %s", label, row["reason"])
        summary.append(row)
    n_negative = sum(bool(r["negative_values"]) for r in summary)
    if n_negative:
        log.info("  %d series with negative values: scored in their own units, without the log transform", n_negative)

    ocfg = cfg["output"]
    lead = internal + ["ts", "value"]
    if results:
        out = pd.concat(results, ignore_index=True)
        out = out[lead + [c for c in out.columns if c not in lead]]
    else:
        out = pd.DataFrame(columns=lead + ["imputed", "is_anomaly", "anomaly_score", "threshold"])
    out["source_file"] = path.name
    if ocfg["only_anomalies"] and not out.empty:
        keep = out["is_anomaly"].astype(bool)
        if "level_shift" in out.columns:  # a level shift is worth keeping even when the vote says no
            keep |= out["level_shift"].astype(bool)
        out = out[keep]
    out = out.rename(columns={**dict(zip(internal, names)), "ts": cols["timestamp"], "value": cols["value"]})
    num_cols = out.select_dtypes(include="float").columns
    out[num_cols] = out[num_cols].round(int(ocfg["decimals"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    # The run time goes in the name, so processing a file with the same name
    # again never overwrites an earlier result.
    out_path = out_dir / f"{path.stem}{ocfg['suffix']}_{run_stamp}.csv"
    out.to_csv(out_path, sep=ocfg["separator"], index=False)
    if ocfg["write_summary"]:
        pd.DataFrame(summary).to_csv(out_dir / f"{path.stem}_summary_{run_stamp}.csv", sep=ocfg["separator"], index=False)

    stats = {
        "series": len(summary),
        "scored": sum(r["status"] == "scored" for r in summary),
        "rows": int(sum(r["n_scored"] for r in summary)),
        "anomalies": int(sum(r["n_anomalies"] for r in summary)),
        "level_shift": int(sum(r.get("n_level_shift", 0) for r in summary)),
        "output": out_path,
    }
    if stats["scored"] == 0:
        log.warning("  no series could be scored in %s (see the summary file)", path.name)
    return stats


def move_file(src: Path, dest_dir: Path) -> Path:
    """Move without overwriting: a timestamp is added if the name already exists."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists():
        dest = dest_dir / f"{src.stem}_{datetime.now():%Y%m%d_%H%M%S}{src.suffix}"
    shutil.move(str(src), str(dest))
    return dest


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(Path(args.config or "./config.yaml"), explicit=args.config is not None)
        period = Period.parse(args.period)
        detection = Detection.parse(
            args.algorithm, args.min_votes if args.min_votes is not None else cfg["voting"]["min_votes"])
    except Exception as exc:  # configuration problems stop the run before any file is touched
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    setup_logging(cfg)

    in_dir, processed_dir = Path(args.input), Path(args.processed)
    error_dir, out_dir = Path(args.error), Path(args.output)
    if not in_dir.is_dir():
        log.error("Input folder does not exist: %s", in_dir)
        return 2

    files = sorted(p for p in in_dir.glob(cfg["input"]["file_pattern"]) if p.is_file())
    log.info("%s: %s | Period: %s | Files: %d",
             "Algorithms" if detection.voting else "Algorithm", detection, period, len(files))
    if not files:
        log.warning("No files matching '%s' in %s", cfg["input"]["file_pattern"], in_dir)
        return 0

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # shared by every result file of this run
    ok = failed = 0
    for path in files:
        log.info("Processing %s", path.name)
        try:
            stats = process_file(path, cfg, detection, period, out_dir, run_stamp)
        except Exception as exc:
            failed += 1
            log.error("  FAILED: %s", exc)
            log.debug("  traceback", exc_info=True)
            dest = move_file(path, error_dir)
            dest.with_name(dest.name + ".error.txt").write_text(
                f"{datetime.now().isoformat(timespec='seconds')}\n{type(exc).__name__}: {exc}\n", encoding="utf-8")
            continue
        ok += 1
        move_file(path, processed_dir)
        shifts = f", {stats['level_shift']} in a level shift" if detection.level_shift else ""
        log.info("  %d/%d series scored, %d rows, %d anomalies%s -> %s",
                 stats["scored"], stats["series"], stats["rows"], stats["anomalies"], shifts, stats["output"])

    log.info("Done: %d file(s) processed, %d in error", ok, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
