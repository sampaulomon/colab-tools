#!/usr/bin/env bash
# Report session, server, tunnel and balance. Uses the kernel channel, not SSH.
. "$(dirname "$0")/env.sh"
"$COLAB" status -s "$SESSION" 2>&1 | tail -3
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "tunnel: up (pid $(cat "$PIDFILE"))"; else echo "tunnel: down"; fi
curl -fsS -m 5 "http://127.0.0.1:$LOCAL_PORT/v1/models" >/dev/null 2>&1 && echo "local endpoint: OK" || echo "local endpoint: no response"
R="$(mktemp /tmp/colab-chk.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
cat > "$R" <<PY
import subprocess
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print("server health:", sh("curl -fsS -m 3 http://127.0.0.1:$REMOTE_PORT/health") or "down")
print(sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))
print(sh("free -g | sed -n 2p; tail -n 2 /content/server.log 2>/dev/null | cut -c1-140"))
PY
rexec "$R" 60
