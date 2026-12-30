#!/bin/sh
set -eu
cd "$(dirname "$0")"
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

files = ['readme.md','requirements.txt','make_zip.sh','simulation/sim.c',
         'verification/bounds.py','verification/certificates.py','experiments/checks.py','controllers/count.py','experiments/deploy.py',
         'experiments/empirical.py','experiments/horizon.py','controllers/learner.py','figure_generation/plots.py','controllers/rolling.py',
         'run.py','simulation/speed.py','test.py']
files += ['data/'+name+'.csv' for name in (
    'aci audit bands bike bike_full bounds dip finite floor groups horizon housing '
    'issued learn paired paths ranks replay reserves short sim spare stress time').split()]
files += ['data/'+name+'.json' for name in 'bike housing quadratic start stationary words'.split()]

with ZipFile('code.zip','w') as z:
    for name in sorted(files):
        info = ZipInfo(name)
        info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644)<<16
        z.writestr(info,Path(name).read_bytes(),compress_type=ZIP_DEFLATED)
with ZipFile('code.zip') as z:
    assert z.testzip() is None
    print(z.filename,len(z.namelist()),'files')
PY
