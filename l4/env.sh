# L4 overrides; sourced by the wrappers, then t4/env.sh applies remaining defaults.
export SESSION="${SESSION:-inkling-l4}"
export GPU=L4
export HF_REPO="${HF_REPO:-ozymandias211/colab-tools-llama-cpp}"   # combined sm_75+sm_89 archive
export ARCHIVE="${ARCHIVE:-llama-server-multi.tar.gz}"
export MODEL_PATTERN="${MODEL_PATTERN:-*UD-Q8_K_XL*}"   # test order: Q8_K_XL, Q4_K_M, IQ4_XS, Q3_K_XL
export N_CPU_MOE="${N_CPU_MOE:-5}"                       # lower step by step until OOM
