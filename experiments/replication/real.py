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


def evaluate(output, full, protocol, x, y, train, design, tune, streams, fold=0):
    ids = np.concatenate([train, design, streams.ravel()] + ([] if tune is None else [tune]))
    assert len(ids) == len(np.unique(ids))
    center, score = datasets.train_model(protocol, x, y, train)
    guide = frontier(center[design], score[design])
    risk, cost = guide['x'], guide['y']
    fit = fit_window(W, K, risk, cost)
    horizon = streams.shape[1]
    housing = protocol == 'housing'
    recipes = {}
    if tune is not None:
        candidates = matching.grid(W, K, risk, cost, fit)
        if housing:
            for quota in range(3, K + 1):
                reset = fit_reset(W, quota, risk, cost)[0]
                candidates[f'reset_{quota}'] = ('reset', quota, reset, 0.0, 0.0)
        recipes = tune_grid(protocol, center, score, tune, horizon, candidates)
        (output / f'{protocol}-{fold}.json').write_text(json.dumps(recipes, indent=2))
    if not housing:
        finite = fit_finite(W, K, horizon // W)
    if protocol in ('pilot', 'bike-random'):
        law = 'housing' if protocol == 'pilot' else 'bike'
        pairs = np.column_stack([center[streams.ravel()], score[streams.ravel()]])
        np.savetxt(output / f'{law}.csv', pairs, delimiter=',', header='center,score', comments='')
        np.testing.assert_allclose(
            pairs, np.loadtxt(f'data/{law}.csv', delimiter=',', skiprows=1), atol=1e-10, rtol=0
        )
    for i, ids in enumerate(streams):
        stream = 100 * (fold + 1) + i + 1 if housing else i
        if housing:
            seed = [2026120516, fold, i]
        else:
            seed = [42310, 1, i] if protocol == 'pilot' else [26020530 + OFFSET[protocol], i]
            metrics = deploy(score[ids], center[ids], W, horizon // W, fit, finite, seed)
            for method, result in metrics.items():
                yield record(protocol, stream, 'nominal', method, result)
        if not recipes:
            continue
        results = matching.deploy_grid(score[ids], center[ids], candidates, seed, W, K)
        if housing:
            for method, key in NOMINAL.items():
                yield record(protocol, stream, 'nominal', method, results[key])
        else:
            yield record(protocol, stream, 'adjusted_base', 'count', results['count_s1'])
        for target, choices in recipes.items():
            for method, recipe in choices.items():
                if recipe:
                    yield record(
                        protocol, stream, target, method, matching.evaluate_mix(results, recipe)
                    )
    if protocol.startswith('bike'):
        full.extend(bike_full(protocol, streams, center, score, risk, cost))
    print(protocol, fold, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--housing', type=Path, default=Path('out/raw'))
    parser.add_argument(
        '--download', action='store_true', help='allow sklearn to fetch California Housing'
    )
    parser.add_argument('--uci', type=Path, default=Path('out/raw'))
    args = parser.parse_args()
    output = Path('out/rebuilt')
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    full = []
    with threadpool_limits(limits=1):
        for i, case in enumerate(datasets.housing(args.housing, args.download)):
            rows.extend(evaluate(output, full, *case, fold=max(0, i - 1)))
        for protocol, x, y, parts in datasets.uci(args.uci):
            rows.extend(
                evaluate(
                    output,
                    full,
                    protocol,
                    x,
                    y,
                    parts['train'],
                    parts['design'],
                    parts['tune'],
                    parts['evaluate'],
                )
            )
    check(full, 'bike_full', ['protocol', 'W', 'T', 'stream'], output)
    check(rows, 'paired', ['protocol', 'stream', 'target', 'method'], output)


if __name__ == '__main__':
    main()
