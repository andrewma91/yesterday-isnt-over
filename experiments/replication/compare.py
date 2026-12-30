from pathlib import Path

import numpy as np
import pandas as pd


def check(rows, name, keys, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    actual = pd.DataFrame(rows).set_index(keys).sort_index()
    actual.to_csv(output / f'{name}.csv')
    expected = pd.read_csv(f'data/{name}.csv', dtype={'target': str}).set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    if not actual.index.is_unique:
        raise ValueError('duplicate run identifiers')
    for field in expected.columns:
        np.testing.assert_allclose(
            actual[field],
            expected[field],
            atol=1e-9,
            rtol=0,
            err_msg=f'{name}: {field}',
            equal_nan=False,
        )
    print(f'{name}: {len(actual)} rows match')
