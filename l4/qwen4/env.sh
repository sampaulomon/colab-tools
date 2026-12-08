#!/usr/bin/env bash
# Qwen4-35B-A3B on Colab, one deployment for L4 and T4.
# Sourced by start.sh / check.sh / bench.sh / stop.sh / sweep.sh / unsloth.sh.
# GPU picks the profile (default L4); QUANT picks the quant (default UD-Q4_K_XL).

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

export GPU="${GPU:-L4}"
export SESSION="${SESSION:-qwen4-$(echo "$GPU" | tr "A-Z" "a-z")}"
export REMOTE_PORT="${REMOTE_PORT:-8092}"
export LOCAL_PORT="${LOCAL_PORT:-8092}"

# Combined sm_75 + sm_89 llama.cpp archive (built by l4/build.sh), so one binary
# serves both GPUs. Must be set here: t4/env.sh would default to the T4-only one.
export HF_REPO="${HF_REPO:-ozymandias211/colab-tools-llama-cpp}"
export ARCHIVE="${ARCHIVE:-llama-server-multi.tar.gz}"

# Model files. Shard 1 is the weights, shard 2 is only the engram table; the
# table is fetched from engram/ instead so it can be swapped without re-downloading.
export MODEL_REPO="${MODEL_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
export QUANT="${QUANT:-UD-Q4_K_XL}"
# Table file for this quant, from Unsloth's engram folder. Default is auto: the
# smallest table matching the quant's own bundled precision, so nothing is traded
# away. Set ENGRAM to IQ4_NL | Q5_1 | Q8_0 | BF16 to swap precisions explicitly.
export ENGRAM="${ENGRAM:-auto}"
if [ "$ENGRAM" = auto ]; then
  case "$QUANT" in
    UD-Q5*) ENGRAM=Q5_1 ;;
    UD-Q6*|UD-Q8*) ENGRAM=Q8_0 ;;
    *) ENGRAM=IQ4_NL ;;
  esac
fi
export MODEL_PATTERN="${MODEL_PATTERN:-$QUANT/*-00001-of-*}"

# Engram offload flags; required, the table is far larger than any Colab GPU.
export LOAD_MODE="${LOAD_MODE:-mmap}"
export LAZY_MODE="${LAZY_MODE:-on}"
export OFFLOAD_TENSOR="${OFFLOAD_TENSOR:-per_layer_token_embd=CPU}"

# Sampling, per the Qwen4 guide. thinking = default mode, off = quick replies.
export THINKING="${THINKING:-on}"
if [ "$THINKING" = on ]; then
  export TEMP="${TEMP:-1.0}"; export TOP_P="${TOP_P:-0.95}"
  export TOP_K="${TOP_K:-20}"; export MIN_P="${MIN_P:-0.0}"
  export PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
else
  export TEMP="${TEMP:-0.7}"; export TOP_P="${TOP_P:-0.8}"
  export TOP_K="${TOP_K:-20}"; export MIN_P="${MIN_P:-0.0}"
  export PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
fi

# Per-GPU profiles. Qwen4 numbers are unmeasured on the T4; those rows inherit
# the Inkling T4 defaults until sweep.sh says otherwise.
case "$GPU" in
  L4)
    # 24.72 GB of weights against 23 GB VRAM, so some offload is needed even at Q4.
    export N_CPU_MOE="${N_CPU_MOE:-2}"
    export CTX="${CTX:-100000}"
    export CACHE_K="${CACHE_K:-q8_0}"; export CACHE_V="${CACHE_V:-q8_0}"
    ;;
  T4)
    export N_CPU_MOE="${N_CPU_MOE:-5}"
    export CTX="${CTX:-40000}"
    export CACHE_K="${CACHE_K:-f16}"; export CACHE_V="${CACHE_V:-f16}"
    ;;
  *) echo "GPU must be L4 or T4 (got $GPU)" >&2; exit 1 ;;
esac

# Shared with the Inkling deployment: no drafter here (the dspark file is model
# specific), single slot, same batch settings that measured best on long prompts.
export MODEL_DRAFT=""
export NP="${NP:-1}"
export BATCH="${BATCH:-2048}"
export UBATCH="${UBATCH:-1024}"
export FLASH_ATTN="${FLASH_ATTN:-on}"
export THREADS="${THREADS:-0}"
export HIGH_MEM="${HIGH_MEM:-0}"        # 1 requests the high-RAM shape (Pro/Pro+)

# Unsloth Studio path (unsloth.sh). The API key comes from your shell only.
export UNSLOTH_PORT="${UNSLOTH_PORT:-8888}"
export UNSLOTH_MODEL="${UNSLOTH_MODEL:-$MODEL_REPO:$QUANT}"

# Local state and logs stay outside the repo (AGENTS.md).
export STATE="${STATE:-/tmp/qwen4-state-${SESSION}}"
export LOGDIR="${LOGDIR:-${TMPDIR:-/tmp}/qwen4-logs}"
export BENCH_LOG="${BENCH_LOG:-$LOGDIR/qwen4-$(echo "$GPU" | tr "A-Z" "a-z")-bench.jsonl}"

# Shared runtime plumbing (COLAB, KEY, rexec) from the T4 layer. Sourced last so
# its plain assignments cannot override the GPU profile chosen above; anything it
# sets that we care about (BATCH, FLASH_ATTN, THREADS, HF_REPO, ARCHIVE) is
# already exported here.
. "$ROOT/t4/env.sh"

# Tunnel helpers shared by start.sh and unsloth.sh.
tunnel_pidfile() { echo "/tmp/colab-tunnel-${SESSION}-$1.pid"; }
# open_tunnel LOCAL REMOTE HEALTH_PATH: (re)open a nohup ssh -L and wait until
# HEALTH_PATH answers 200 locally; returns 1 if the forward never comes up.
open_tunnel() {
  local lport="$1" rport="$2" path="$3" pf code=""
  pf="$(tunnel_pidfile "$lport")"
  [ -f "$pf" ] && kill "$(cat "$pf")" 2>/dev/null || true
  mkdir -p "$LOGDIR"
  nohup ssh -N -L "127.0.0.1:$lport:127.0.0.1:$rport" -i "$KEY" \
    -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION -i $KEY" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 \
    -o ExitOnForwardFailure=yes root@colab >"$LOGDIR/tunnel-$SESSION-$lport.log" 2>&1 </dev/null &
  echo $! > "$pf"
  for _ in $(seq 30); do
    code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$lport$path" || true)"
    [ "$code" = 200 ] && return 0
    kill -0 "$(cat "$pf")" 2>/dev/null || break
    sleep 2
  done
  echo "tunnel on $lport not healthy (last http $code); log $LOGDIR/tunnel-$SESSION-$lport.log" >&2
  return 1
}
