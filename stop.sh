#!/usr/bin/env bash
# Close the tunnel and stop the Colab session (stops billing).
set -euo pipefail
. "$(dirname "$0")/env.sh"
[ -f "$PIDFILE" ] && { kill "$(cat "$PIDFILE")" 2>/dev/null || true; rm -f "$PIDFILE"; echo "tunnel closed"; }
"$COLAB" stop -s "$SESSION" && echo "session $SESSION stopped"
