"""Turn raw sensor logs into one row of features per vehicle per day of use."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

# The 7 sensors left out never change in this dataset, so they carry no information.
SENSORS = {
    "s2": "Compressor inlet-stage temperature",
    "s3": "Compressor outlet temperature",
    "s4": "Turbine outlet temperature",
    "s7": "Compressor outlet pressure",
    "s8": "Fan speed",
    "s9": "Core speed",
    "s11": "Static pressure at compressor outlet",
    "s12": "Fuel flow ratio",
    "s13": "Corrected fan speed",
    "s14": "Corrected core speed",
    "s15": "Bypass ratio",
    "s17": "Bleed enthalpy",
    "s20": "High-pressure coolant bleed",
    "s21": "Low-pressure coolant bleed",
}
LEVEL_WINDOW = 10   # recent average, to calm sensor noise
TREND_WINDOW = 30   # how fast each reading is drifting
MIN_HISTORY = 20    # fewer cycles than this and we refuse to predict
FEATURES = ["cycles_used"] + [f"{s}_{k}" for s in SENSORS for k in ("level", "trend")]


def load(split):
    return pd.read_csv(DATA / f"{split}_FD001.txt", sep=r"\s+", header=None, names=COLS)


def slope(y):
    """Least-squares slope per cycle for each column of y."""
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return x @ y / (x @ x)


def vehicle_features(log):
    """Features from everything known about one vehicle so far. Uses the past only."""
    if len(log) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} cycles of data, got {len(log)}")
    x = log[list(SENSORS)].to_numpy(float)
    level, trend = x[-LEVEL_WINDOW:].mean(0), slope(x[-TREND_WINDOW:])
    return np.concatenate([[len(x)], np.column_stack([level, trend]).ravel()])


def training_table():
    """Every usable moment in every training engine's life, with true cycles left."""
    rows, left, unit = [], [], []
    for u, log in load("train").groupby("unit"):
        for t in range(MIN_HISTORY, len(log) + 1):
            rows.append(vehicle_features(log.iloc[max(0, t - TREND_WINDOW):t]) if t <= TREND_WINDOW
                        else _with_age(log.iloc[t - TREND_WINDOW:t], t))
            left.append(len(log) - t)
            unit.append(u)
    return np.array(rows), np.array(left), np.array(unit)


def _with_age(window, age):
    f = vehicle_features(window)
    f[0] = age
    return f


def test_table():
    """The 100 held-out engines, cut off at an unknown point before failure."""
    x = np.array([vehicle_features(g) for _, g in load("test").groupby("unit")])
    return x, np.loadtxt(DATA / "RUL_FD001.txt").astype(int)
