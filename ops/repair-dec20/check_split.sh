#!/bin/bash
set -euo pipefail
cd ~/rose-paper-dec10
py=/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python
tmp=$(mktemp -d "/tmp/rose-ms-verify-$SLURM_JOB_ID-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
d=/grogu/user/buh/outputs/rose-paper-dec10/joint/PickCube-v1/data/manifest.json
"$py" - "$d" "$tmp/ids.json" <<'PY'
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps(r['source_ids']['train']))
print(r['source'],flush=True)
PY
src=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source"])' "$d")
export TMPDIR="$tmp" PYTHONPATH="$PWD/ManiSkill" OMP_NUM_THREADS=1
"$py" ops/repair-dec20/train_split.py scripts/ip_pick_md20261028/prepare.py "$tmp/ids.json" "$src" "$tmp/data"
"$py" - "$d" "$tmp/data" <<'PY'
import json,sys,h5py,numpy as np
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text());w=Path(sys.argv[2])
n=json.loads((w/'manifest.json').read_text());assert all(n[k]==r[k] for k in ['source_sha256','source_ids','source_seeds'])
with h5py.File(w/'train.h5') as a,h5py.File(w/'eval.h5') as b:
 for k in ('action_min','action_max','state_min','state_max'):
  np.testing.assert_array_equal(a['meta/'+k][()],b['meta/'+k][()])
print('verified original 500/100 source identities and shared train-only action/state statistics')
PY
