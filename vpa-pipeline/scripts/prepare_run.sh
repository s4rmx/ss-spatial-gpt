#!/usr/bin/env bash
# Prepare data/runs/{run_id} from data/incoming/{run_id}
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:?Usage: prepare_run.sh <run_id>}"
DATA_ROOT="${VPA_DATA_ROOT:-$ROOT/data}"

export PYTHONPATH="${ROOT}/packages/common:${PYTHONPATH:-}"
python3 - <<PY
from pathlib import Path
from vpa_common.paths import prepare_run

data_root = Path("${DATA_ROOT}")
run_id = "${RUN_ID}"
paths = prepare_run(data_root=data_root, run_id=run_id, copy_videos=True)
print(f"Prepared {paths.run_dir}")
print(f"  inputs: {paths.inputs}")
print(f"  meta:   {paths.meta_path()} exists={paths.meta_path().exists()}")
for which in (1, 2):
    v = paths.scan_video(which)
    print(f"  scan{which}: {v} exists={v.exists()}")
PY
