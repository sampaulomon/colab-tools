#!/usr/bin/env bash
# One-time: build llama-server for sm_75 and sm_89 on an L4 runtime, upload to HF_REPO.
# Needs HF_TOKEN (write access) in the environment. Not run automatically: bills an L4 session.
set -euo pipefail
. "$(dirname "$0")/env.sh"; . "$(dirname "$0")/../t4/env.sh"
[ -n "${HF_TOKEN:-}" ] || { echo "set HF_TOKEN with write access" >&2; exit 1; }
"$COLAB" status -s "$SESSION" >/dev/null 2>&1 || "$COLAB" new -s "$SESSION" --gpu L4
R="$(mktemp /tmp/colab-build.XXXXXX.py)"; trap 'rm -f "$R"' EXIT
cat > "$R" <<PY
import subprocess, os
def run(c): subprocess.run(c, shell=True, check=True)
run("nproc; cd /content && rm -rf llama.cpp && git clone --depth 1 https://github.com/ggml-org/llama.cpp")
run("cd /content/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='75;89' -DLLAMA_CURL=OFF && cmake --build build --target llama-server -j\$(nproc)")
run("cd /content/llama.cpp/build/bin && tar -czf /content/$ARCHIVE llama-server *.so*")
run("pip -q install -U huggingface_hub && HF_TOKEN=$HF_TOKEN hf upload $HF_REPO /content/$ARCHIVE $ARCHIVE")
print("BUILD_DONE")
PY
rexec "$R" 3600
