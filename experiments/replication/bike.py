import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.deploy import WINDOW_SIZE, replay
from simulation.speed import build

from .compare import check

POLICIES = ('tail', 'count', 'guard')
ROUNDS = 64 * WINDOW_SIZE
OUTPUT = Path('out/rebuilt/bike')


def reduce_trace(folder, stream):
    centers = np.loadtxt('data/bike.csv', delimiter=',', skiprows=1, usecols=0)
    edges = np.sort(np.r_[centers, 1 - centers])
    prefix = np.r_[0.0, edges.cumsum()]
    observed = []
    with (OUTPUT / f'{stream}.bin').open('wb') as out:
        for policy in POLICIES:
            trace = np.memmap(
                folder / f'{policy}.bin', mode='r', dtype='float64', shape=(66, WINDOW_SIZE, 3)
            )
            risk, cut, width = trace[2:].transpose(2, 0, 1)
            risk.tofile(out)
            pos = np.searchsorted(edges, cut, side='right')
            fixed = (prefix[pos] + cut * (len(edges) - pos)) / len(centers)
            observed.append([1000 * width.mean(), 1000 * fixed.mean()])
    np.savetxt(OUTPUT / f'{stream}.txt', observed)


def capture(stream):
    with TemporaryDirectory(dir=OUTPUT) as folder:
        replay('bike', stream, 66, audit_dir=Path(folder))
        reduce_trace(Path(folder), stream)


def contributions(bands):
    group = pd.cut(bands.hi, [-1, 0.09, 0.10, 0.11, 1])
    return (bands.expected_diff - bands.local_diff).groupby(group, observed=True).sum()


def inspect_edges(bands, saved):
    edges = bands.hi.to_numpy()[1:-2]
    below = np.zeros(len(edges), dtype=int)
    above = np.zeros_like(below)
    for stream in range(24):
        path = OUTPUT / f'{stream}.bin'
        requests = np.memmap(path, mode='r', dtype='float64', shape=(3, ROUNDS))[0]
        for i, edge in enumerate(edges):
            close = requests[np.abs(requests - edge) < 1e-12]
            below[i] += np.count_nonzero(close <= edge)
            above[i] += np.count_nonzero(close > edge)
    difference = (bands.tail_mass - saved.tail_mass).cumsum().to_numpy()[1:-2]
    shift = np.rint(difference * 24 * ROUNDS).astype(int)
    diagnostic = pd.DataFrame(
        {'edge': edges, 'cumulative_difference': shift, 'near_left': below, 'near_right': above}
    )
    diagnostic.to_csv(OUTPUT / 'edges.csv', index=False)
    print('Shifts compatible with near-edge counts:', np.all((-above <= shift) & (shift <= below)))


def compare_bands():
    bands = pd.read_csv(OUTPUT / 'bands.csv')
    saved = pd.read_csv('data/bands.csv')
    np.testing.assert_array_equal(bands.hi, saved.hi)
    delta = bands - saved
    delta['hi'] = bands.hi
    delta.to_csv(OUTPUT / 'bin-differences.csv', index=False)
    exact = np.allclose(bands, saved, atol=1e-9, rtol=0)
    print('Individual request bins match within 1e-9:', exact)
    if not exact:
        inspect_edges(bands, saved)
    for key in ['expected_diff', 'local_diff']:
        np.testing.assert_allclose(bands[key].sum(), saved[key].sum(), atol=1e-9, rtol=0)
    actual = contributions(bands)
    print(actual)
    np.testing.assert_array_equal(actual.round(3), contributions(saved).round(3))


def validate():
    expected = pd.read_csv(OUTPUT / 'expected.csv')
    rows = []
    for stream in range(24):
        issued = np.loadtxt(OUTPUT / f'{stream}.txt')
        for i, policy in enumerate(POLICIES):
            observed, bank_cutoff = issued[i]
            estimate = expected.iloc[stream * len(POLICIES) + i]
            rows.append(
                {
                    'policy': policy,
                    'stream': stream,
                    'observed': observed,
                    'bank_cutoff': bank_cutoff,
                    'expected': estimate.expected,
                    'local': estimate.local,
                }
            )
    # Both learner starts use the same requests after the two setup blocks.
    rows.extend([dict(row, policy='ref') for row in rows if row['policy'] == 'tail'])
    check(rows, 'audit', ['policy', 'stream'], OUTPUT.parent)
    compare_bands()
    gap = pd.DataFrame(rows).groupby('policy')[['expected', 'observed']].mean()
    print('Bike, blocks 3–66, learner minus count')
    print(gap.loc['tail'] - gap.loc['count'])


def integrate():
    exe = OUTPUT / 'integrate'
    run(['c++', '-std=c++17', '-O3', 'simulation/bike.cpp', '-o', exe], check=True)
    run([exe, OUTPUT, '24'], check=True)
    validate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    build()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(capture, range(24)))
    integrate()
    for stream in range(24):
        (OUTPUT / f'{stream}.bin').unlink()


if __name__ == '__main__':
    main()
