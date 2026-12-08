#!/usr/bin/env bash
# Serve Qwen4 with Unsloth Studio (Unsloth defaults) on an existing session.
# Starts Studio under nohup if needed, opens a checked tunnel to local
# UNSLOTH_PORT, then loads UNSLOTH_MODEL under nohup and waits until Studio
# reports it loaded. UNSLOTH_STUDIO_API_KEY comes from your shell, never the repo.
# NO_WAIT=1 returns right after the load request is sent.
set -euo pipefail
. "$(dirname "$0")/env.sh"

: "${UNSLOTH_STUDIO_API_KEY:?set UNSLOTH_STUDIO_API_KEY (see ~/.zshrc)}"
case "$UNSLOTH_STUDIO_API_KEY" in
  sk-unsloth-*) ;;
  *) echo "UNSLOTH_STUDIO_API_KEY must be a Studio key starting with sk-unsloth-" >&2; exit 1 ;;
esac
"$COLAB" status -s "$SESSION" >/dev/null 2>&1 \
  || { echo "no session $SESSION; run start.sh or set SESSION" >&2; exit 1; }
mkdir -p "$LOGDIR"

R="$(mktemp /tmp/qwen4-unsloth.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
cat > "$R" <<PY
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
if out("curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$UNSLOTH_PORT/api/health") == "200":
    print("STUDIO_UP"); raise SystemExit
be = out("python3 -c 'import studio,os;print(os.path.join(os.path.dirname(studio.__file__),\"backend\"))' 2>/dev/null")
if not be:
    print("NO_STUDIO: run 'pip install unsloth && unsloth studio setup' on the runtime"); raise SystemExit(1)
# Full access lets an API key load models; without it Studio refuses the load.
subprocess.Popen(f"cd {be} && UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1 nohup python3 -c 'from colab import start; start(cloudflare=False)' > /content/unsloth-studio.log 2>&1 < /dev/null &", shell=True)
print("STUDIO_STARTED")
PY
rexec "$R" 30

URL="http://127.0.0.1:$UNSLOTH_PORT"
open_tunnel "$UNSLOTH_PORT" "$UNSLOTH_PORT" /api/health || {
  # Studio may still be booting; a second attempt covers the slow first start.
  sleep 20; open_tunnel "$UNSLOTH_PORT" "$UNSLOTH_PORT" /api/health; }
echo "tunnel pid $(cat "$(tunnel_pidfile "$UNSLOTH_PORT")") -> $URL"

AUTH="Authorization: Bearer $UNSLOTH_STUDIO_API_KEY"
status() { curl -s -m 10 -H "$AUTH" "$URL/api/inference/status"; }
loaded() { status | python3 -c 'import sys,json; d=json.load(sys.stdin); print("yes" if d.get("loaded") else ("busy" if d.get("load_in_flight") else "no"))' 2>/dev/null || echo err; }

s="$(loaded)"
[ "$s" = err ] && { echo "status call failed; check the key and $URL" >&2; exit 1; }
if [ "$s" = yes ]; then
  echo "model already loaded"; exit 0
fi
if [ "$s" = no ]; then
  LOADLOG="$LOGDIR/unsloth-load-$SESSION.log"
  echo "loading $UNSLOTH_MODEL (detached, log $LOADLOG)"
  nohup curl -sS -m 3600 -X POST "$URL/api/inference/load" \
    -H "$AUTH" -H "Content-Type: application/json" \
    -d "{\"model_path\":\"$UNSLOTH_MODEL\"}" >"$LOADLOG" 2>&1 </dev/null &
else
  echo "a load is already in flight; waiting for it"
fi

[ "${NO_WAIT:-0}" = 1 ] && exit 0
for _ in $(seq 120); do
  sleep 15
  case "$(loaded)" in
    yes) echo "model loaded; OpenAI API at $URL/v1"; exit 0 ;;
    no) echo "load stopped without a model; see $LOGDIR/unsloth-load-$SESSION.log" >&2; exit 1 ;;
  esac
done
echo "still loading after 30 min; rerun to keep waiting" >&2; exit 1
