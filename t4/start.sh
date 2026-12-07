#!/usr/bin/env bash
# Create (if needed) the Colab session, fetch prebuilt llama-server from HF in
# parallel with the model, start llama-server, then open the local tunnel.
set -euo pipefail
. "$(dirname "$0")/env.sh"
if ! "$COLAB" status -s "$SESSION" >/dev/null 2>&1; then
  echo "creating $GPU session $SESSION"; "$COLAB" new -s "$SESSION" --gpu "$GPU"
fi
R="$(mktemp /tmp/colab-start.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
cat > "$R" <<PY
import subprocess, os
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
if sh("curl -fsS http://127.0.0.1:$REMOTE_PORT/health").returncode == 0:
    print("ALREADY_UP"); raise SystemExit
sh("mkdir -p /content/bin /content/models; pip -q install -U huggingface_hub >/dev/null 2>&1")
# model and binary download in parallel
m = subprocess.Popen("hf download $MODEL_REPO --include '$MODEL_PATTERN' --local-dir /content/models > /content/dl.log 2>&1", shell=True)
b = subprocess.Popen("hf download $HF_REPO --local-dir /content/bin > /content/bin.log 2>&1 && cd /content/bin && tar -xzf $ARCHIVE", shell=True)
if b.wait() != 0: print("BIN_FETCH_FAILED (archive not on HF yet?)"); print(sh("tail -3 /content/bin.log").stdout); raise SystemExit(1)
if m.wait() != 0: print("MODEL_FETCH_FAILED"); print(sh("tail -3 /content/dl.log").stdout); raise SystemExit(1)
if "$MODEL_DRAFT":
    if sh("hf download $MODEL_REPO --include '$MODEL_DRAFT' --local-dir /content/models > /content/dl-draft.log 2>&1").returncode != 0: print("DRAFT_FETCH_FAILED"); print(sh("tail -3 /content/dl-draft.log").stdout); raise SystemExit(1)
gguf = sh("find /content/models -name '$MODEL_PATTERN' -name '*.gguf' | head -1").stdout.strip()
draft = sh("find /content/models -name '$MODEL_DRAFT' | head -1").stdout.strip() if "$MODEL_DRAFT" else ""
env = dict(os.environ, LD_LIBRARY_PATH="/content/bin:" + os.environ.get("LD_LIBRARY_PATH",""))
cmd = ["/content/bin/llama-server","-m",gguf,"--host","127.0.0.1","--port","$REMOTE_PORT",
  "-ngl","99","-fa","$FLASH_ATTN","--n-cpu-moe","$N_CPU_MOE","-c","$CTX","-np","$NP","-ctk","$CACHE_K","-ctv","$CACHE_V","-t",str(int("$THREADS") or os.cpu_count()),"-tb",str(int("$THREADS") or os.cpu_count()),"-b","$BATCH","-ub","$UBATCH"]
if draft: cmd += ["--model-draft",draft,"--spec-type","$SPEC_TYPE","--spec-draft-n-max","$SPEC_N_MAX"]
subprocess.Popen(cmd, stdout=open("/content/server.log","w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
print("SERVER_STARTED", gguf, draft)
PY
rexec "$R" 1800
echo "waiting for /v1/models"
W="$(mktemp /tmp/colab-wait.XXXXXX.py)"
cat > "$W" <<PY
import subprocess, time
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
for _ in range(120):
    if sh("curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$REMOTE_PORT/v1/models") == "200": print("READY"); raise SystemExit
    if not sh("pgrep -f bin/llama-server"): print("SERVER_DIED"); break
    time.sleep(5)
print("NOT_READY"); print(sh("tail -15 /content/server.log")); raise SystemExit(1)
PY
rexec "$W" 700; rm -f "$W"
[ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null || true
nohup ssh -N -L "127.0.0.1:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" -i "$KEY" \
  -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION -i $KEY" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 \
  -o ExitOnForwardFailure=yes root@colab >/tmp/colab-tunnel-$SESSION.log 2>&1 &
echo $! > "$PIDFILE"; echo "tunnel pid $(cat "$PIDFILE") -> http://127.0.0.1:$LOCAL_PORT"
