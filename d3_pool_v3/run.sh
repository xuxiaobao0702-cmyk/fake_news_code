#!/usr/bin/env bash
set -eu
exec python -u "$(dirname -- "$0")/run.py" "$@"
