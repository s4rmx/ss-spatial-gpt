#!/usr/bin/env bash
# Shared path helpers for Kodifly VPA scripts.

kodifly_init_paths() {
  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  TOPDIR="$(cd "$script_dir/../.." && pwd)"
  KODIFLY="$TOPDIR/kodifly"
  PIPELINE="$KODIFLY/pipeline"

  if [[ -z "${OUTPUT_ROOT:-}" ]]; then
    OUTPUT_ROOT="${KODIFLY_OUTPUT_DIR:-$TOPDIR/dataset/site_runs}"
  fi
  OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
  mkdir -p "$OUTPUT_ROOT"
  export OUTPUT_ROOT
  export STELLA_TOOLS_IMAGE="${STELLA_TOOLS_IMAGE:-vpa-pipeline-stella-tools:latest}"
}

# Run a pipeline .py via the stella-tools image (open3d etc. baked in).
# Preserves host absolute paths by bind-mounting PIPELINE, OUTPUT_ROOT, and
# any extra dirs listed in STELLA_PY_MOUNTS (space-separated).
#
# Usage: kodifly_python /abs/path/to/script.py [args...]
kodifly_python() {
  local image="${STELLA_TOOLS_IMAGE:-vpa-pipeline-stella-tools:latest}"
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "ERROR: missing image $image" >&2
    echo "Build it with: docker compose --profile build build stella-tools" >&2
    echo "  (or: docker build -f docker/Dockerfile.stella-tools -t $image .)" >&2
    return 1
  fi

  local -a vols=(
    -v "$PIPELINE:$PIPELINE:ro"
    -v "$OUTPUT_ROOT:$OUTPUT_ROOT"
  )
  local m seen=""
  for m in $PIPELINE $OUTPUT_ROOT ${STELLA_PY_MOUNTS:-}; do
    [[ -z "$m" ]] && continue
    m="$(realpath -m "$m")"
    case " $seen " in
      *" $m "*) continue ;;
    esac
    seen+=" $m"
    # PIPELINE/OUTPUT_ROOT already mounted above; only add extras
    if [[ "$m" != "$PIPELINE" && "$m" != "$OUTPUT_ROOT" ]]; then
      if [[ -d "$m" ]]; then
        vols+=(-v "$m:$m")
      elif [[ -e "$m" ]]; then
        vols+=(-v "$(dirname "$m"):$(dirname "$m")")
      fi
    fi
  done

  docker run --rm --user "$(id -u):$(id -g)" \
    "${vols[@]}" \
    -e HOME=/tmp \
    -e PYTHONPATH="$PIPELINE" \
    -w "$PIPELINE" \
    "$image" \
    "$@"
}

# Remove --output-dir / --output-root from "$@" and set OUTPUT_ROOT.
# Usage: kodifly_parse_output_dir "$@" ; set -- "${KODIFLY_REMAINING[@]}"
kodifly_parse_output_dir() {
  KODIFLY_REMAINING=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --output-dir|--output-root)
        if [[ $# -lt 2 ]]; then
          echo "Missing value for $1" >&2
          return 1
        fi
        OUTPUT_ROOT="$2"
        shift 2
        ;;
      *)
        KODIFLY_REMAINING+=("$1")
        shift
        ;;
    esac
  done
}
