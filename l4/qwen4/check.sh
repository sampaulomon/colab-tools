#!/usr/bin/env bash
# Session, server and tunnel state: llama-server (start.sh) and Unsloth Studio
# (unsloth.sh). Read-only; never starts or stops anything.
set -euo pipefail
. "$(dirname "$0")/env.sh"

if [ -f "$STATE" ]; then
  echo "state: $(paste -sd' ' "$STATE")"
else
  echo "state: none (start.sh not run for $SESSION)"
fi

if ! "$COLAB" status -s "$SESSION" 2>&1 | head -3; then
  echo "session $SESSION not reachable" >&2; exit 1
fi

R="$(mktemp /tmp/qwen4-check.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
cat > "$R" <<PY
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
def code(url): return out("curl -s -o /dev/null -w '%{http_code}' -m 5 " + url)
print("-- llama-server (remote)")
pid = out("pgrep -f bin/llama-server | head -1")
if pid:
    print(out("tr '\\\\0' ' ' < /proc/%s/cmdline | fold -w 160 | sed 's/^/  /'" % pid))
    print("rss_mb", out("awk '/VmRSS/{print int(\$2/1024)}' /proc/%s/status" % pid))
    print("health", code("http://127.0.0.1:$REMOTE_PORT/health"))
    print(out("tail -4 /content/server.log"))
else:
    print("not running")
print("-- unsloth studio (remote)")
spid = out("pgrep -f '[f]rom colab import start' | head -1")
print("pid", spid or "not running")
if spid:
    print("health", code("http://127.0.0.1:$UNSLOTH_PORT/api/health"))
print("vram", out("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))
PY
rexec "$R" 30 || echo "remote probe failed (colab exec dropped); rerun" >&2

echo "-- tunnels (local)"
for port in "$LOCAL_PORT" "$UNSLOTH_PORT"; do
  pf="$(tunnel_pidfile "$port")"
  [ "$port" = "$UNSLOTH_PORT" ] && path=/api/health || path=/health
  if [ -f "$pf" ] && kill -0 "$(cat "$pf")" 2>/dev/null; then
    echo "$port: pid $(cat "$pf") up; local http $(curl -s -o /dev/null -w '%{http_code}' -m 8 "http://127.0.0.1:$port$path" || true)"
  else
    echo "$port: no live tunnel"
  fi
done

if [ -n "${UNSLOTH_STUDIO_API_KEY:-}" ] && curl -s -o /dev/null -m 5 "http://127.0.0.1:$UNSLOTH_PORT/api/health"; then
  echo "-- studio model"
  curl -s -m 10 -H "Authorization: Bearer $UNSLOTH_STUDIO_API_KEY" "http://127.0.0.1:$UNSLOTH_PORT/api/inference/status" \
    | python3 -c 'import sys,json; d=json.load(sys.stdin); print("loaded", d.get("loaded"), "in_flight", d.get("load_in_flight"))' 2>/dev/null \
    || echo "status unavailable"
fi
