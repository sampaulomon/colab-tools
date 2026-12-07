# L4 overrides; sourced by the wrappers, then t4/env.sh applies remaining defaults.
# Best measured config for coding: Q4_K_XL plus the dspark drafter, 100000 context (see RESEARCH.md).
export SESSION="${SESSION:-inkling-l4}"
export GPU=L4
export HF_REPO="${HF_REPO:-ozymandias211/colab-tools-llama-cpp}"   # combined sm_75+sm_89 archive
export ARCHIVE="${ARCHIVE:-llama-server-multi.tar.gz}"
export MODEL_PATTERN="${MODEL_PATTERN:-*UD-Q4_K_XL*}"
export MODEL_DRAFT="${MODEL_DRAFT:-dspark-Inkling-2-Mini-Q8_0.gguf}"   # unset or empty to run without a drafter
export SPEC_N_MAX="${SPEC_N_MAX:-8}"                     # 8 to 16 are equal; 4 is slower
export N_CPU_MOE="${N_CPU_MOE:-0}"                       # all experts on the GPU with Q4
export CTX="${CTX:-100000}"                              # 110000 fails with a CUDA allocation error when the drafter is loaded
export CACHE_K="${CACHE_K:-q8_0}"
export CACHE_V="${CACHE_V:-q8_0}"
export NP="${NP:-1}"
