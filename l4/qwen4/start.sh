#!/usr/bin/env bash
# Create the session if needed, fetch binary + quant + engram table on the runtime
# under nohup, start llama-server with the Qwen4 flags, then open a checked tunnel.
# Bills a Colab session. Safe to re-run: steps already done are skipped.
set -euo pipefail
. "$(dirname "$0")/env.sh"

mkdir -p "$LOGDIR"
LOG="$LOGDIR/qwen4-$SESSION-start.log"

if ! "$COLAB" status -s "$SESSION" >/dev/null 2>&1; then
  echo "creating $GPU session $SESSION"
  if [ "$HIGH_MEM" = 1 ]; then
    "$COLAB" new -s "$SESSION" --gpu "$GPU" --high-mem true
  else
    "$COLAB" new -s "$SESSION" --gpu "$GPU"
  fi
fi

R="$(mktemp /tmp/qwen4-start.XXXXXX.py)"; trap 'rm -f "$R"' EXIT

# 1. Kick off downloads detached. colab exec drops long connections, so the
#    fetch runs under nohup on the runtime and is polled with short calls.
cat > "$R" <<PY
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
if out("curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$REMOTE_PORT/health") == "200":
    print("ALREADY_UP"); raise SystemExit
if out("pgrep -f qwen4-fetch.sh"):
    print("FETCH_RUNNING"); raise SystemExit
open("/content/qwen4-fetch.sh", "w").write("""set -e
mkdir -p /content/bin /content/models
pip -q install -U huggingface_hub >/dev/null 2>&1
( hf download $HF_REPO $ARCHIVE --local-dir /content/bin > /content/bin.log 2>&1 && cd /content/bin && tar -xzf $ARCHIVE ) &
b=\$!
hf download $MODEL_REPO --include '$MODEL_PATTERN' --exclude '$QUANT/*-00002-of-*' --local-dir /content/models > /content/dl.log 2>&1 &
m=\$!
hf download $MODEL_REPO --include 'engram/*$ENGRAM*' --local-dir /content/models > /content/dl-engram.log 2>&1 &
e=\$!
wait \$b || { echo BIN_FETCH_FAILED; exit 1; }
wait \$m || { echo MODEL_FETCH_FAILED; exit 1; }
wait \$e || { echo ENGRAM_FETCH_FAILED; exit 1; }
echo FETCH_DONE
""")
subprocess.Popen("rm -f /content/qwen4-fetch.status; nohup bash /content/qwen4-fetch.sh > /content/qwen4-fetch.status 2>&1 < /dev/null &", shell=True)
print("FETCH_STARTED")
PY
first="$(rexec "$R" 60 | tee -a "$LOG" | tail -1)"
echo "$first"

if [ "$first" != ALREADY_UP ]; then
  # 2. Poll the fetch with short calls.
  cat > "$R" <<'PY'
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
st = out("tail -1 /content/qwen4-fetch.status 2>/dev/null")
if out("pgrep -f qwen4-fetch.sh") and not st.endswith("_FAILED"):
    print("RUNNING", out("du -sh /content/models 2>/dev/null | cut -f1"))
else:
    print(st or "NO_STATUS")
PY
  while :; do
    s="$(rexec "$R" 30 2>/dev/null | tail -1 || echo RETRY)"
    case "$s" in
      FETCH_DONE) echo "downloads done"; break ;;
      *_FAILED|NO_STATUS) echo "fetch failed: $s (see /content/*.log on the runtime)" >&2; exit 1 ;;
      *) echo "fetch: $s"; sleep 30 ;;
    esac
  done | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1

  # 3. Validate files and binary, then launch llama-server detached.
  cat > "$R" <<PY
import subprocess, os, json
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
gguf = out("find /content/models -path '*/$QUANT/*' -name '*-00001-of-*.gguf' | head -1")
ple = out("find /content/models/engram -name '*$ENGRAM*' | head -1")
if not gguf: print("NO_MODEL_FILE"); raise SystemExit(1)
if not ple: print("NO_ENGRAM_FILE"); raise SystemExit(1)
lib = "/content/bin:/usr/local/cuda-13.0/compat"
if "--ple" not in out("LD_LIBRARY_PATH=%s /content/bin/llama-server --help 2>&1" % lib):
    print("BINARY_TOO_OLD: llama-server has no --ple; rebuild with l4/build.sh"); raise SystemExit(1)
env = dict(os.environ, LD_LIBRARY_PATH=lib + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
th = str(int("$THREADS") or os.cpu_count())
cmd = ["/content/bin/llama-server","-m",gguf,"--ple",ple,
  "--host","127.0.0.1","--port","$REMOTE_PORT",
  "-ngl","99","-fa","$FLASH_ATTN","--n-cpu-moe","$N_CPU_MOE","-c","$CTX","-np","$NP",
  "-ctk","$CACHE_K","-ctv","$CACHE_V","-t",th,"-tb",th,
  "-b","$BATCH","-ub","$UBATCH",
  "--load-mode","$LOAD_MODE","--lazy-mode","$LAZY_MODE","-ot","$OFFLOAD_TENSOR",
  "--jinja","--temp","$TEMP","--top-p","$TOP_P","--top-k","$TOP_K","--min-p","$MIN_P"]
if "$THINKING" != "on": cmd += ["--reasoning","off","--presence-penalty","$PRESENCE_PENALTY"]
subprocess.run("pkill -f bin/llama-server", shell=True)
subprocess.Popen(cmd, stdout=open("/content/server.log","w"), stderr=subprocess.STDOUT,
                 stdin=subprocess.DEVNULL, env=env, start_new_session=True)
json.dump({"quant":"$QUANT","engram":"$ENGRAM","gpu":"$GPU","port":int("$REMOTE_PORT"),
           "model":gguf,"ple":ple,"n_cpu_moe":"$N_CPU_MOE","ctx":"$CTX"},
          open("/content/qwen4.state","w"))
print("SERVER_STARTED")
PY
  rexec "$R" 60 | tee -a "$LOG"

  # 4. Wait for the server with short polls.
  cat > "$R" <<PY
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
if out("curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$REMOTE_PORT/v1/models") == "200":
    print("READY")
elif not out("pgrep -f bin/llama-server"):
    print("SERVER_DIED"); print(out("grep -m5 -iE 'error|exceed|failed' /content/server.log"))
else:
    print("LOADING")
PY
  ok=0
  for _ in $(seq 90); do
    s="$(rexec "$R" 30 2>/dev/null || echo RETRY)"
    case "$s" in
      READY*) ok=1; break ;;
      SERVER_DIED*) echo "$s" | tee -a "$LOG" >&2; exit 1 ;;
    esac
    sleep 10
  done
  [ "$ok" = 1 ] || { echo "server not ready after 15 min; check.sh shows the log" >&2; exit 1; }
  echo "server ready" | tee -a "$LOG"
fi

open_tunnel "$LOCAL_PORT" "$REMOTE_PORT" /health
printf '%s\n' "$SESSION" "$LOCAL_PORT" "$QUANT" "$ENGRAM" "$GPU" "$N_CPU_MOE" "$CTX" > "$STATE"
echo "tunnel pid $(cat "$(tunnel_pidfile "$LOCAL_PORT")") -> http://127.0.0.1:$LOCAL_PORT ($QUANT on $GPU)"
