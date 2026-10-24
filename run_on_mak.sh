#!/usr/bin/env bash
# Run the KITE pipeline entirely on MAK Drive.
set -euo pipefail
ROOT="/Volumes/MAK Drive/kite"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

export KITE_DATA_ROOT="${KITE_DATA_ROOT:-$ROOT/data}"
export KITE_CACHE_ROOT="${KITE_CACHE_ROOT:-$ROOT/cache/v2}"
export KITE_OUTPUT_ROOT="${KITE_OUTPUT_ROOT:-$ROOT/pipeline_outputs}"

exec "$@"
