#!/usr/bin/env bash
# Find the smallest --n-cpu-moe that loads, by restarting llama-server in place.
# Each step relaunches detached with a new N and polls /v1/models with short
# calls (colab exec drops long connections). Run after start.sh so the files exist.
set -euo pipefail
. "$(dirname "$0")/env.sh"

LADDER="${LADDER:-0 2 4 5 6 8 10 12}"
[ -f "$STATE" ] || { echo "run start.sh first (no $STATE)" >&2; exit 1; }
S=()
while IFS= read -r _v; do S+=("$_v"); done < "$STATE"   # session port quant engram gpu n ctx
SESSION="${S[0]:-$SESSION}"; QUANT="${S[2]:-$QUANT}"; ENGRAM="${S[3]:-$ENGRAM}"; CTX="${S[6]:-$CTX}"

R="$(mktemp /tmp/qwen4-sweep.XXXXXX.py)"; P="$(mktemp /tmp/qwen4-poll.XXXXXX.py)"
trap 'rm -f "$R" "$P"' EXIT

cat > "$P" <<PY
import subprocess
def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
if out("curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$REMOTE_PORT/v1/models") == "200":
    print("OK", out("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))
elif not out("pgrep -f bin/llama-server"):
    print("FAIL", out("grep -m3 -iE 'error|exceed|failed' /content/server.log | tr '\\\\n' ' '"))
else:
    print("LOADING")
PY

for N in $LADDER; do
  cat > "$R" <<PY
import subprocess, os, time, json
st = json.load(open("/content/qwen4.state"))
subprocess.run("pkill -f bin/llama-server", shell=True); time.sleep(4)
lib = "/content/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ, LD_LIBRARY_PATH=lib + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
th = str(int("$THREADS") or os.cpu_count())
cmd = ["/content/bin/llama-server","-m",st["model"],"--ple",st["ple"],
  "--host","127.0.0.1","--port","$REMOTE_PORT","-ngl","99","-fa","$FLASH_ATTN",
  "--n-cpu-moe","$N","-c","$CTX","-np","$NP","-ctk","$CACHE_K","-ctv","$CACHE_V",
  "-b","$BATCH","-ub","$UBATCH","-t",th,"-tb",th,
  "--load-mode","$LOAD_MODE","--lazy-mode","$LAZY_MODE","-ot","$OFFLOAD_TENSOR",
  "--jinja","--temp","$TEMP","--top-p","$TOP_P","--top-k","$TOP_K","--min-p","$MIN_P"]
if "$THINKING" != "on": cmd += ["--reasoning","off","--presence-penalty","$PRESENCE_PENALTY"]
subprocess.Popen(cmd, stdout=open("/content/server.log","w"), stderr=subprocess.STDOUT,
                 stdin=subprocess.DEVNULL, env=env, start_new_session=True)
st["n_cpu_moe"] = "$N"; json.dump(st, open("/content/qwen4.state","w"))
print("TRY N=$N")
PY
  rexec "$R" 30 | tail -1
  res="TIMEOUT"
  for _ in $(seq 40); do
    sleep 10
    s="$(rexec "$P" 30 2>/dev/null | tail -1 || echo RETRY)"
    case "$s" in OK*|FAIL*) res="$s"; break ;; esac
  done
  echo "N=$N $res"
  case "$res" in
    OK*) sed -i.bak "6s/.*/$N/" "$STATE" && rm -f "$STATE.bak"
         echo "smallest loading N_CPU_MOE=$N (server left running)"; exit 0 ;;
  esac
done
echo "no N in '$LADDER' loaded" >&2; exit 1
