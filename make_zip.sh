#!/bin/sh
set -eu
cd "$(dirname "$0")"
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

files = [
    'make_zip.sh',
    'readme.md',
    'requirements.txt',
    'run.py',
    'test.py',
    'controllers/count.py',
    'controllers/learner.py',
    'controllers/rolling.py',
    'experiments/checks.py',
    'experiments/deploy.py',
    'experiments/empirical.py',
    'experiments/horizon.py',
    'experiments/replication/aci.py',
    'experiments/replication/bike.py',
    'experiments/replication/compare.py',
    'experiments/replication/datasets.py',
    'experiments/replication/fitting.py',
    'experiments/replication/laws.py',
    'experiments/replication/matching.py',
    'experiments/replication/nominal.py',
    'experiments/replication/real.py',
    'experiments/replication/stress.py',
    'figure_generation/plots.py',
    'simulation/aci_refit.c',
    'simulation/bike.cpp',
    'simulation/sim.c',
    'simulation/speed.py',
    'verification/bounds.py',
    'verification/certificates.py',
]
csv_names = (
    'aci aci_refit audit bands bike bike_full bounds dip finite floor groups horizon housing '
    'issued learn paired paths ranks replay reserves short sim spare stress time'
)
json_names = 'bike housing quadratic start stationary words'
files.extend(f'data/{name}.csv' for name in csv_names.split())
files.extend(f'data/{name}.json' for name in json_names.split())

with ZipFile('code.zip', 'w') as archive:
    for name in sorted(files):
        info = ZipInfo(name)
        info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
        archive.writestr(info, Path(name).read_bytes(), compress_type=ZIP_DEFLATED)

with ZipFile('code.zip') as archive:
    assert archive.testzip() is None
    print(archive.filename, len(archive.namelist()), 'files')
PY
