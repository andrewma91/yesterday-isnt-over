from pathlib import Path
from subprocess import run, Popen, PIPE
import numpy as np

exe = Path('out/sim')


def build():
    exe.parent.mkdir(exist_ok=True)
    if not exe.exists() or exe.stat().st_mtime < Path('simulation/sim.c').stat().st_mtime:
        run(['cc', '-O3', '-std=c11', 'simulation/sim.c', '-lm', '-o', exe], check=True)


def samples(*args):
    build()
    with Popen([exe, *map(str, args)], stdout=PIPE, text=True) as p:
        for row in p.stdout:
            yield tuple(map(float, row.split()))
        if p.wait():
            raise RuntimeError('simulation failed')


def aci(W, eta, target, blocks=400, seed=99):
    x = np.array(list(samples('aci', W, eta, target, blocks, seed, 0)))
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def tune(W, blocks=40):
    s = np.cbrt(W)
    best = (np.inf, 0, 0)
    for radius, step, seed in [(3, 0.5, 5), (0.4, 0.2, 6)]:
        _, l, r = best
        for x in np.arange(l - radius, l + radius + 0.01, step):
            for y in np.arange(
                -4 if seed == 5 else r - radius, 2.01 if seed == 5 else r + 0.41, step
            ):
                cost, _ = aci(W, np.exp(x) / s**2, 0.25 - y * s / W, blocks, seed)
                best = min(best, (cost, x, y))
    _, l, r = best
    return np.exp(l) / s**2, 0.25 - r * s / W
