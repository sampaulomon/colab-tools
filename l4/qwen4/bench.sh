#!/usr/bin/env bash
# Throughput benchmark against the tunnel from the last start.sh.
# PROMPT=file NGEN=tokens RUNS=n THINKING=on|off ./l4/qwen4/bench.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"

PROMPT="${PROMPT:-$ROOT/data/code-slice.txt}"
NGEN="${NGEN:-256}"
RUNS="${RUNS:-1}"
[ -f "$PROMPT" ] || { echo "prompt file not found: $PROMPT" >&2; exit 1; }
curl -s -o /dev/null -m 8 "http://127.0.0.1:$LOCAL_PORT/health" \
  || { echo "no server on http://127.0.0.1:$LOCAL_PORT; run start.sh" >&2; exit 1; }
mkdir -p "$LOGDIR"

for i in $(seq 1 "$RUNS"); do
  python3 - "$PROMPT" "$LOCAL_PORT" "$NGEN" "$THINKING" "$TEMP" "$TOP_P" "$TOP_K" "$MIN_P" \
            "$PRESENCE_PENALTY" "$SESSION" "$GPU" "$QUANT" "$ENGRAM" "$N_CPU_MOE" "$CTX" "$i" \
            "$COLAB" "$BENCH_LOG" <<'PY'
import json, os, sys, time, urllib.request, urllib.error, subprocess
(prompt_file, port, ngen, thinking, temp, top_p, top_k, min_p, pp,
 session, gpu, quant, engram, ncpu, ctx, run_no, colab, bench_log) = sys.argv[1:]

body = {
    "prompt": open(prompt_file).read(),
    "n_predict": int(ngen),
    "temperature": float(temp),
    "top_p": float(top_p), "top_k": int(top_k), "min_p": float(min_p),
    "presence_penalty": float(pp),
    "cache_prompt": False,
}
if thinking != "on":
    body["reasoning"] = False

req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time()
try:
    r = json.load(urllib.request.urlopen(req, timeout=3600))
except urllib.error.HTTPError as e:
    print(json.dumps({"error": f"HTTP {e.code}", "detail": e.read().decode()[:300]})); sys.exit(1)
wall = time.time() - t0
t = r.get("timings", {})

# Load counters come from a separate short exec call: colab drops long connections.
probe = (
    "import subprocess\n"
    "def out(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()\n"
    "pid = out('pgrep -f bin/llama-server | head -1')\n"
    'print(out("awk \'/VmRSS/{print int($2/1024)}\' /proc/" + pid + "/status") if pid else "?")\n'
    "print(out('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits'))\n"
)
probe_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "qwen4-probe.py")
open(probe_path, "w").write(probe)
res = subprocess.run([colab, "exec", "-s", session, "-f", probe_path, "--timeout", "60"],
                     capture_output=True, text=True)
rss, vram = (res.stdout.split() + ["?", "?"])[:2]

row = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "session": session, "gpu": gpu, "quant": quant, "engram": engram,
    "n_cpu_moe": ncpu, "ctx": ctx, "thinking": thinking, "run": int(run_no),
    "prompt_tokens": t.get("prompt_n"),
    "prompt_tok_s": round(t.get("prompt_per_second", 0) or 0, 1),
    "gen_tokens": t.get("predicted_n"),
    "gen_tok_s": round(t.get("predicted_per_second", 0) or 0, 1),
    "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
    "wall_s": round(wall, 1), "server_rss_mb": rss, "vram_used_miib": vram,
    "stop": r.get("stop_type"),
}
line = json.dumps(row)
print(line)
with open(bench_log, "a") as fh:
    fh.write(line + "\n")
PY
done
