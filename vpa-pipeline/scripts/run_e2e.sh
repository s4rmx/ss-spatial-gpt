#!/usr/bin/env bash
# End-to-end local pipeline: prepare → stella → matching → enrich → site-report
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ID="${1:?Usage: run_e2e.sh <run_id> [--from-stage STAGE] [--skip-stella] [--skip-report]}"
shift || true

FROM_STAGE="stella"
SKIP_STELLA=0
SKIP_REPORT=0
SKIP_MATCHING=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-stage)
      FROM_STAGE="$2"
      shift 2
      ;;
    --skip-stella)
      SKIP_STELLA=1
      shift
      ;;
    --skip-matching)
      SKIP_MATCHING=1
      shift
      ;;
    --skip-report)
      SKIP_REPORT=1
      shift
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

# Load .env if present
if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

DATA_ROOT="${VPA_DATA_ROOT:-$ROOT/data}"
RUN_DIR="$DATA_ROOT/runs/$RUN_ID"
COMPOSE="docker compose --env-file $ROOT/.env.example"
if [[ -f "$ROOT/.env" ]]; then
  COMPOSE="docker compose --env-file $ROOT/.env"
fi

stage_rank() {
  case "$1" in
    prepare) echo 0 ;;
    stella) echo 1 ;;
    matching) echo 2 ;;
    enrich) echo 3 ;;
    site_report) echo 4 ;;
    *) echo 99 ;;
  esac
}
FROM_RANK="$(stage_rank "$FROM_STAGE")"

should_run() {
  local stage="$1"
  local rank
  rank="$(stage_rank "$stage")"
  [[ "$rank" -ge "$FROM_RANK" ]]
}

echo "=== VPA E2E run_id=$RUN_ID ==="
echo "DATA_ROOT=$DATA_ROOT"
echo "FROM_STAGE=$FROM_STAGE"

# Always prepare
bash "$ROOT/scripts/prepare_run.sh" "$RUN_ID"

export PYTHONPATH="${ROOT}/packages/common:${PYTHONPATH:-}"

update_status() {
  local stage="$1" state="$2" msg="${3:-}"
  python3 - <<PY
from pathlib import Path
from vpa_common.paths import RunPaths, update_stage_status
paths = RunPaths.from_run_dir(Path("${RUN_DIR}"))
update_stage_status(paths, "${stage}", "${state}", message="${msg}")
print(f"status: ${stage}=${state}")
PY
}

plog() {
  # Usage: plog '<json object with "event" key>'
  # Example: plog '{"event":"start","stage":"matching"}'
  local payload="$1"
  python3 - <<PY
import json
from pathlib import Path
from vpa_common.process_log import ProcessLogger
fields = json.loads("""${payload}""")
event = fields.pop("event")
ProcessLogger(Path("${RUN_DIR}"), "${RUN_ID}").event("e2e", event, **fields)
PY
}

time_stage_start() {
  STAGE_T0=$(date +%s.%N)
  plog "{\"event\":\"start\",\"stage\":\"$1\"}"
}

time_stage_end() {
  local stage="$1" status="$2" msg="${3:-}"
  local t1 dur
  t1=$(date +%s.%N)
  dur=$(python3 -c "print(round(float('${t1}') - float('${STAGE_T0}'), 3))")
  if [[ -n "$msg" ]]; then
    plog "{\"event\":\"end\",\"stage\":\"${stage}\",\"status\":\"${status}\",\"duration_s\":${dur},\"message\":\"${msg}\"}"
  else
    plog "{\"event\":\"end\",\"stage\":\"${stage}\",\"status\":\"${status}\",\"duration_s\":${dur}}"
  fi
}

E2E_T0=$(date +%s.%N)
plog "{\"event\":\"start\",\"from_stage\":\"${FROM_STAGE}\"}"
echo "Process log: $RUN_DIR/logs/process.log"

if should_run stella && [[ "$SKIP_STELLA" != "1" ]]; then
  update_status stella running
  time_stage_start stella
  if [[ -f "$RUN_DIR/stella/scan1_final/manifest.json" && "${FORCE_STELLA:-0}" != "1" ]]; then
    echo "Skipping Stella (export exists). FORCE_STELLA=1 to redo."
    update_status stella skipped "export exists"
    time_stage_end stella skipped "export exists"
  else
    if bash "$ROOT/workers/stella/run_stella.sh" "$RUN_DIR"; then
      update_status stella succeeded
      time_stage_end stella ok
    else
      update_status stella failed
      time_stage_end stella error
      plog '{"event":"end","status":"error","message":"stella failed"}'
      exit 1
    fi
  fi
elif [[ "$SKIP_STELLA" == "1" ]]; then
  update_status stella skipped "user skip"
  plog '{"event":"skip","stage":"stella","status":"skipped","message":"user skip"}'
fi

if should_run matching && [[ "$SKIP_MATCHING" != "1" ]]; then
  update_status matching running
  time_stage_start matching
  if $COMPOSE run --rm \
    -e VPA_OUTPUT_ROOT="/data/runs/$RUN_ID" \
    matching \
    --run-dir "/data/runs/$RUN_ID"; then
    update_status matching succeeded
    time_stage_end matching ok
  else
    update_status matching failed
    time_stage_end matching error
    plog '{"event":"end","status":"error","message":"matching failed"}'
    exit 1
  fi
elif [[ "$SKIP_MATCHING" == "1" ]]; then
  update_status matching skipped "user skip"
  plog '{"event":"skip","stage":"matching","status":"skipped","message":"user skip"}'
fi

if should_run enrich; then
  update_status enrich running
  time_stage_start enrich
  if $COMPOSE run --rm \
    -e VPA_OUTPUT_ROOT="/data/runs/$RUN_ID" \
    -e STELLA_EXPORT="/data/runs/$RUN_ID/stella/scan1_final" \
    site-report \
    --output-root "/data/runs/$RUN_ID" --site-root "/data/runs/$RUN_ID" enrich; then
    update_status enrich succeeded
    time_stage_end enrich ok
    if $COMPOSE run --rm --entrypoint python matching -m matching.export_pair_stations --run-dir "/data/runs/$RUN_ID"; then
      echo "Station spheres: $RUN_DIR/figures/matched_pair_station_trajectory.ply"
    else
      echo "[warn] matched-pair station sphere export failed (enrich JSON still valid)" >&2
    fi
  else
    update_status enrich failed
    time_stage_end enrich error
    plog '{"event":"end","status":"error","message":"enrich failed"}'
    exit 1
  fi
fi

if should_run site_report && [[ "$SKIP_REPORT" != "1" ]]; then
  update_status site_report running
  time_stage_start site_report
  if $COMPOSE run --rm \
    -e VPA_OUTPUT_ROOT="/data/runs/$RUN_ID" \
    -e STELLA_EXPORT="/data/runs/$RUN_ID/stella/scan1_final" \
    site-report \
    --output-root "/data/runs/$RUN_ID" --site-root "/data/runs/$RUN_ID" site-report; then
    update_status site_report succeeded
    time_stage_end site_report ok
  else
    update_status site_report failed
    time_stage_end site_report error
    plog '{"event":"end","status":"error","message":"site_report failed"}'
    exit 1
  fi
elif [[ "$SKIP_REPORT" == "1" ]]; then
  update_status site_report skipped "user skip"
  plog '{"event":"skip","stage":"site_report","status":"skipped","message":"user skip"}'
fi

E2E_T1=$(date +%s.%N)
E2E_DUR=$(python3 -c "print(round(float('${E2E_T1}') - float('${E2E_T0}'), 3))")
plog "{\"event\":\"end\",\"status\":\"ok\",\"duration_s\":${E2E_DUR}}"

echo ""
echo "=== E2E complete: $RUN_DIR ==="
echo "Report: $RUN_DIR/ai/site_change_report.html"
echo "Logs:   $RUN_DIR/logs/process.log"
echo "Chat:   ./scripts/chat.sh $RUN_ID"
