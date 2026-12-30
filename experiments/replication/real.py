import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import datasets, matching
from .compare import check
from .fitting import fit_finite, fit_reset, fit_window, frontier
from .nominal import deploy

W, K = 80, 8
NOMINAL = {'reset': 'reset_8', 'count': 'count_s1', 'guard': 'guard_s1', 'aci': 'aci_0.1_0.005'}
OFFSET = {'bike-random': 0, 'bike-chronological': 1, 'bike-future-shuffled': 1, 'wine-random': 10}


def tune_grid(protocol, center, score, tune, horizon, candidates):
    housing = protocol == 'housing'
    runs = []
    for repeat in range(4 if housing else 3):
        for i, group in enumerate(tune.reshape(-1, horizon)):
            if housing:
                order_seed = [2026120514, repeat, i]
                replay_seed = [2026120515, repeat, i]
            else:
                base = [26020521 + OFFSET[protocol], repeat, i]
                order_seed, replay_seed = base + [0], base + [1]
            ids = np.random.default_rng(order_seed).permutation(group)
            results = matching.deploy_grid(score[ids], center[ids], candidates, replay_seed, W, K)
            runs.append(results)
    means = {
        name: {
            field: float(np.mean([run[name][field] for run in runs]))
            for field in ('width', 'miss_rate')
        }
        for name in candidates
    }
    base = means['count_s1']['miss_rate']
    families = ('reset', 'guard', 'count', 'aci') if housing else matching.FAMILIES
    recipes = {
        str(t): {family: matching.mix_to_target(means, family, t) for family in families}
        for t in matching.TARGETS
    }
    if housing:
        recipes['reset_coverage_adjustment'] = {
            'reset': matching.mix_to_target(means, 'reset', base)
        }
        recipes['count_base'] = {'slack': matching.mix_to_target(means, 'slack', base)}
    else:
        recipes['adjusted_base'] = {'slack': matching.mix_to_target(means, 'slack', base)}
    return recipes


def record(protocol, stream, target, method, result):
    return dict(
        protocol=protocol,
        stream=stream,
        target=target,
        method=method,
        **{key: result[key] for key in ('width', 'miss_rate', 'full_rate', 'peak')},
    )


def bike_full(protocol, streams, center, score, risk, cost):
    for window, horizons in [(40, [40, 160, 640]), (80, [80, 320, 640]), (160, [160, 640])]:
        quota = window // 10
        fit = fit_window(window, quota, risk, cost)
        for horizon in horizons:
            blocks = horizon // window
            finite = fit_finite(window, quota, blocks)
            for i, stream in enumerate(streams):
                ids = stream[:horizon]
                seed = [26020530 + OFFSET[protocol], i]
                stats = deploy(score[ids], center[ids], window, blocks, fit, finite, seed)
                yield {
                    'protocol': protocol,
                    'W': window,
                    'T': horizon,
                    'stream': i,
                    'full_map': stats['count']['full_rate'],
                }
