#!/usr/bin/env bash
# Run one experiment. Usage:
#   scripts/run_experiment.sh configs/multi_sine.json [--override key=value ...]
#
# The interpreter can be chosen with the PY environment variable, e.g.
#   PY=python3.11 scripts/run_experiment.sh configs/regime_switch.json
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"

if [[ $# -lt 1 ]]; then
	echo "usage: $(basename "$0") <config.json> [--override key=value ...]" >&2
	exit 2
fi

CONFIG="$1"
shift

cd "$PROJECT_ROOT"
exec "$PY" src/experiment.py --config "$CONFIG" "$@"
