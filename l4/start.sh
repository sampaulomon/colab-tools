#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$0")/env.sh"
exec "$(dirname "$0")/../t4/start.sh" "$@"
