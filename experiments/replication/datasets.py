"""Read official archives, make the fixed splits, and freeze fitted regressors."""

import csv
import itertools
import zipfile
from io import TextIOWrapper

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BIKE_FEATURES = (
    'hr',
    'mnth',
    'weekday',
    'holiday',
    'workingday',
    'temp',
    'atemp',
    'hum',
    'windspeed',
    'weathersit',
)


def load_bike(path):
    with zipfile.ZipFile(path) as archive, archive.open('hour.csv') as source:
        rows = list(csv.DictReader(TextIOWrapper(source, encoding='utf-8', newline='')))
    counts = np.array([int(row['cnt']) for row in rows])
    assert len(rows) == 17379 and (counts >= 0).all()
    assert np.array_equal(counts, [int(row['casual']) + int(row['registered']) for row in rows])
    times = np.array(
        [np.datetime64(f'{row["dteday"]}T{int(row["hr"]):02d}') for row in rows],
        dtype='datetime64[h]',
    )
    assert (np.diff(times).astype(int) > 0).all()
    x = np.array([[float(row[name]) for name in BIKE_FEATURES] for row in rows])
    angle = 2 * np.pi * x[:, 0] / 24
    return np.c_[x, np.sin(angle), np.cos(angle)], np.minimum(counts, 1000) / 1000, counts, times


def load_wine(path):
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.endswith('winequality-white.csv'))
        with archive.open(member) as source:
            rows = list(
                csv.reader(TextIOWrapper(source, encoding='utf-8', newline=''), delimiter=';')
            )
    assert rows[0][-1] == 'quality'
    data = np.array(rows[1:], dtype=float)
    assert data.shape == (4898, 12)
    assert np.all((data[:, -1] >= 0) & (data[:, -1] <= 10))
    return data[:, :-1], data[:, -1] / 10, data[:, -1], np.arange(len(data))
