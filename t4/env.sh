# Shared settings; override via environment.
SESSION="${SESSION:-inkling}"
REMOTE_PORT="${REMOTE_PORT:-8090}"
LOCAL_PORT="${LOCAL_PORT:-8090}"
GPU="${GPU:-T4}"
HF_REPO="${HF_REPO:-ozymandias211/inkling-2-mini-llama-cpp-t4}"
MODEL_REPO="${MODEL_REPO:-unsloth/Inkling-2-Mini-GGUF}"
MODEL_PATTERN="${MODEL_PATTERN:-*UD-Q4_K_XL*}"
ARCHIVE="${ARCHIVE:-llama-server-t4.tar.gz}"
N_CPU_MOE="${N_CPU_MOE:-5}"   # T4 best: 5 (4 and 0 OOM at -c 4096); l4/env.sh sets its own default; raise if VRAM OOM
CTX="${CTX:-80000}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-1024}"
MODEL_DRAFT="${MODEL_DRAFT:-}"   # optional draft model file pattern; empty runs without speculative decoding
SPEC_TYPE="${SPEC_TYPE:-draft-dspark}"
SPEC_N_MAX="${SPEC_N_MAX:-2}"
NP="${NP:-1}"
CACHE_K="${CACHE_K:-f16}"
CACHE_V="${CACHE_V:-f16}"
FLASH_ATTN="${FLASH_ATTN:-on}"
THREADS="${THREADS:-0}"   # 0 uses all CPU cores
COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
KEY="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
PIDFILE="/tmp/colab-tunnel-${SESSION}-${LOCAL_PORT}.pid"
rexec() { # run a python file on the runtime via the kernel channel
  "$COLAB" exec -s "$SESSION" -f "$1" --timeout "${2:-600}"
}
