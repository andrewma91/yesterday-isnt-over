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
