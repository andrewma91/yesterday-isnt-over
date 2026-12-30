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


def generator(*parts):
    return np.random.default_rng(np.random.SeedSequence(parts))


def partition(order, n_train, n_design, n_tune, n_test, horizon):
    offsets = np.cumsum([0, n_train, n_design, n_tune, n_test])
    roles = [order[a:b] for a, b in itertools.pairwise(offsets)]
    assert len(np.unique(np.concatenate(roles))) == sum((n_train, n_design, n_tune, n_test))
    return {
        'train': roles[0],
        'design': roles[1],
        'tune': roles[2],
        'evaluate': roles[3].reshape(-1, horizon),
        'unused': order[offsets[-1] :],
    }


def grouped_wine_partition(features):
    order = generator(26020511).permutation(len(features))
    degree = np.empty_like(order)
    degree[order] = np.arange(len(order))
    groups = {}
    for i in order:
        groups.setdefault(tuple(features[i]), []).append(i)
    available = list(groups.values())
    packed = []
    for target in (2300, 600, 320, 320, 320, 320, 320, 320):
        chosen, deferred = [], []
        for group in available:
            if len(group) <= target - len(chosen):
                chosen.extend(group)
            else:
                deferred.append(group)
        if len(chosen) != target:
            raise RuntimeError('Cannot construct exact non-overlapping Wine Quality groups')
        packed.extend(sorted(chosen, key=degree.__getitem__))
        available = deferred
    packed.extend(row for group in available for row in group)
    return partition(np.asarray(packed), 2300, 600, 640, 1280, 320)


def housing(folder, download):
    data = fetch_california_housing(data_home=folder, download_if_missing=download)
    x, y = data.data, data.target / 6
    assert x.shape == (20640, 8) and np.all((0 <= y) & (y <= 1))
    order = generator(71000).permutation(len(y))
    pilot = generator(905781).permutation(order[12960:]).reshape(8, 960)
    yield 'pilot', x, y, order[:10320], order[10320:12960], None, pilot

    ids = np.arange(len(y))
    test = generator(2026120501).permutation(np.setdiff1d(ids, pilot))[:8640].reshape(3, 3, 960)
    remaining = generator(2026120501, 1).permutation(np.setdiff1d(ids, test))
    for fold, streams in enumerate(test):
        train = generator(2026120511 + fold).choice(remaining[2880:], 8640, replace=False)
        yield 'housing', x, y, train, remaining[:960], remaining[960:2880], streams


def uci(folder):
    x, y, _, _ = load_bike(folder / 'bike-uci.zip')
    order = generator(26020501).permutation(len(y))
    for protocol, ids in [('bike-random', order), ('bike-chronological', np.arange(len(y)))]:
        parts = partition(ids, 8600, 1600, 1920, 5120, 640)
        yield protocol, x, y, parts
    parts = parts.copy()
    parts['evaluate'] = np.array(
        [generator(26020502, i).permutation(stream) for i, stream in enumerate(parts['evaluate'])]
    )
    yield 'bike-future-shuffled', x, y, parts
    x, y, _, _ = load_wine(folder / 'wine-uci.zip')
    yield 'wine-random', x, y, grouped_wine_partition(x)


def train_model(protocol, x, y, train):
    if protocol.startswith('bike'):
        model = HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.08,
            l2_regularization=1.0,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=26020510,
        )
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(x[train], y[train])
    center = np.clip(model.predict(x), 0, 1)
    return center, np.abs(y - center)
