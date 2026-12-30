from pathlib import Path
from subprocess import run

import numpy as np
import pandas as pd


def main():
    output = Path('out/rebuilt/aci')
    output.mkdir(parents=True, exist_ok=True)
    exe = output / 'refit'
    run(['cc', '-O3', '-std=c11', 'simulation/aci_refit.c', '-lm', '-o', exe], check=True)
    for row in pd.read_csv('data/aci_refit.csv').itertuples():
        path = output / f'{row.W}.csv'
        with path.open('w') as file:
            run([exe, str(row.W)], stdout=file, check=True, timeout=720)
        grid = pd.read_csv(path)
        assert grid.seed.tolist() == [5] * 169 + [6] * 25 + [0]
        assert grid.peak.max() <= row.cap
        heldout = grid.iloc[-1]
        best = grid.iloc[:-1].sort_values('mean', kind='stable').iloc[0]
        np.testing.assert_array_equal(best[['step', 'target']], heldout[['step', 'target']])
        print(
            row.W, 'printed', row.kit_scaled_excess, 'refit', round(heldout['mean'], 5), flush=True
        )
        np.testing.assert_allclose(
            heldout[['step', 'target']], [row.step, row.target], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            heldout[['mean', 'se']], [row.refit_excess, row.refit_se], atol=5.01e-6, rtol=0
        )


if __name__ == '__main__':
    main()
