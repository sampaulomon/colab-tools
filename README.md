# colab-tools

Scripts to run Inkling-2-Mini (llama.cpp, UD-Q4_K_XL GGUF) on a Google Colab T4 or L4 runtime and reach it through a local tunnel.

## Prerequisites

- A Colab account with compute units.
- The unofficial `google-colab-cli` (provides the `colab` command, default path `~/.local/bin/colab`). Install it with `uv tool install google-colab-cli` and sign in once.
- An SSH key for the tunnel (default `~/.ssh/id_ed25519_colab`).
- `curl`, `jq`.

## Usage

    ./t4/start.sh    # create the session if needed, fetch binary and model, start the server, open the tunnel
    ./t4/check.sh    # report session, server and tunnel state
    ./t4/stop.sh     # close the tunnel and stop the session

The server is then at `http://127.0.0.1:8090` (OpenAI compatible API).

## Qwen4-35B-A3B (L4 or T4)

`l4/qwen4/` runs Qwen4-35B-A3B GGUF on an L4 (or a T4 with `GPU=T4`) from the same combined archive, with no rebuild. It serves either through `llama-server` (`start.sh`, local port 8092) or through Unsloth Studio with its default parameters (`unsloth.sh`, local port 8888, needs `UNSLOTH_STUDIO_API_KEY` in your shell). `check.sh`, `bench.sh`, `sweep.sh` and `stop.sh` cover status, benchmarks, the `N_CPU_MOE` search and teardown. Logs go to `/tmp/qwen4-logs`. See `l4/qwen4/README.md`.

## Settings

All settings live in `t4/env.sh` and can be overridden through the environment: `SESSION`, `GPU`, `REMOTE_PORT`, `LOCAL_PORT`, `HF_REPO`, `MODEL_REPO`, `MODEL_PATTERN`, `MODEL_DRAFT`, `SPEC_TYPE`, `SPEC_N_MAX`, `N_CPU_MOE`, `CTX`, `NP`, `CACHE_K`, `CACHE_V`, `FLASH_ATTN`, `THREADS`, `BATCH`, `UBATCH`, `COLAB_BIN`, `COLAB_SSH_KEY`. An empty `MODEL_DRAFT` runs without speculative decoding.

`HF_REPO` defaults to `ozymandias211/inkling-2-mini-llama-cpp-t4`, a prebuilt T4 `llama-server` archive. It is built for sm_75 only, so it does not run on L4.

## Notes

The L4 defaults are UD-Q4_K_XL (17.6 GB), the `dspark-Inkling-2-Mini-Q8_0.gguf` drafter with `SPEC_N_MAX=8`, `N_CPU_MOE=0`, `CTX=100000`, `NP=1` and a q8_0 KV cache, `BATCH=2048` and `UBATCH=1024`. This measured about 68 tok/s generation on a Swift prompt; 110000 context fails with a CUDA allocation error when the drafter is loaded. The default context on the T4 is 80000 tokens and its default architecture is sm_75 only (`N_CPU_MOE=5`).

`HF_REPO` defaults to `ozymandias211/colab-tools-llama-cpp`, the combined sm_75+sm_89 archive; `l4/build.sh` builds and uploads it. An empty `MODEL_DRAFT` runs without speculative decoding (fits larger contexts).

## Levers and results

All numbers are single runs; treat gaps under about 5% as noise. `tok/s` is single-stream generation.

**L4 (Q4_K_XL + drafter), 100000 context, N=8:**

| Lever | Values | Best | Result |
|---|---|---|---|
| Speculative decoding | none, N=4, N=8, N=12, N=16 | N=8 | 30 -> 69.4 tok/s (90% acceptance) |
| Context | 80000, 100000, 110000 | 100000 | 68.0 tok/s (~22,270 MiB); 110000 fails (CUDA alloc) |
| NP (slots) | 1, 2 | 1 | 69.4 vs 25.5 tok/s aggregate |
| KV cache | f16, q8_0 | q8_0 | fits 100k |
| UBATCH | 512, 1024 | 1024 | best long-prompt throughput |

**L4 (Q8_K_XL, no drafter, 80000 context), N_CPU_MOE=5:**

| Lever | Values | Best | Result |
|---|---|---|---|
| N_CPU_MOE | 5, 9, 12 | 5 | 462.1 prompt tok/s, ~19.2 tok/s gen, 358 MiB free |
| UBATCH | 512, 1024 | 1024 | best long-prompt throughput |

**T4 (Q4_K_XL, no drafter, CTX=4096), sweep N_CPU_MOE:**

| N_CPU_MOE | 12 | 9 | 7 | 6 | 5 | 4 | 0 |
|---|---|---|---|---|---|---|---|
| Generation tok/s | 3.6 | 5.1 | 7.4 | 9.8 | 11.8 | OOM | OOM |

N=8 is the smallest config on the N-sweep plateau (N=12, 16 are within noise). N_CPU_MOE=5 on the T4 is the smallest value that still loads.

See `RESEARCH.md` for measured speeds and limits and `APPROACH.md` for the full reasoning.

## Disclaimer

This project is not affiliated with Google. It relies on the unofficial `google-colab-cli`, and Colab usage is subject to Google's terms and compute unit billing. The Inkling-2-Mini model and the prebuilt llama.cpp archives on Hugging Face keep their own licenses. The MIT license below covers only the scripts in this repository.

## License

MIT
