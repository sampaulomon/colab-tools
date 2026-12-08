#!/usr/bin/env bash
# Stop the local tunnels (llama-server and Unsloth Studio), then the remote
# llama-server and Studio. Stops the Colab session too unless KEEP_SESSION=1.
set -euo pipefail
. "$(dirname "$0")/env.sh"

for port in "$LOCAL_PORT" "$UNSLOTH_PORT"; do
  pf="$(tunnel_pidfile "$port")"
  if [ -f "$pf" ]; then
    kill "$(cat "$pf")" 2>/dev/null && echo "tunnel $port stopped" || echo "tunnel $port already gone"
    rm -f "$pf"
  fi
done

if [ "${KEEP_SESSION:-0}" = 1 ]; then
  R="$(mktemp /tmp/qwen4-stop.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
  cat > "$R" <<'PY'
import subprocess, time
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
out("pkill -f bin/llama-server; pkill -f '[f]rom colab import start'")
time.sleep(3)
print("llama-server", out("pgrep -f bin/llama-server") or "stopped")
print("studio", out("pgrep -f '[f]rom colab import start'") or "stopped")
PY
  rexec "$R" 30 || echo "remote stop failed (colab exec dropped); rerun" >&2
  echo "session $SESSION kept running"
else
  # Stopping the session ends every process on it, so no remote kill is needed.
  "$COLAB" stop -s "$SESSION" 2>&1 | tail -2
fi
rm -f "$STATE"
