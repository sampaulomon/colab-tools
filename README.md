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

## Settings

All settings live in `t4/env.sh` and can be overridden through the environment: `SESSION`, `GPU`, `REMOTE_PORT`, `LOCAL_PORT`, `HF_REPO`, `MODEL_REPO`, `MODEL_PATTERN`, `MODEL_DRAFT`, `SPEC_TYPE`, `SPEC_N_MAX`, `N_CPU_MOE`, `CTX`, `NP`, `CACHE_K`, `CACHE_V`, `FLASH_ATTN`, `THREADS`, `BATCH`, `UBATCH`, `COLAB_BIN`, `COLAB_SSH_KEY`. An empty `MODEL_DRAFT` runs without speculative decoding.

`HF_REPO` defaults to `ozymandias211/inkling-2-mini-llama-cpp-t4`, a prebuilt T4 `llama-server` archive. It is built for sm_75 only, so it does not run on L4.

## Notes

The default context is 80000 tokens (`CTX`). Prompt processing uses `BATCH=2048` and `UBATCH=1024`; a larger `UBATCH` speeds up long prompts but needs more free VRAM. L4 scripts are in `l4/`. Its defaults are UD-Q4_K_XL, the `dspark-Inkling-2-Mini-Q8_0.gguf` drafter with `SPEC_N_MAX=8`, `N_CPU_MOE=0`, `CTX=100000`, `NP=1` and a q8_0 KV cache. This measured about 68 tok/s generation on a Swift prompt; 110000 context fails with a CUDA allocation error when the drafter is loaded. Set `MODEL_DRAFT=` to drop the drafter and fit larger contexts. `HF_REPO` defaults to `ozymandias211/colab-tools-llama-cpp`, the combined sm_75+sm_89 archive; `l4/build.sh` builds and uploads it.

See `RESEARCH.md` for measured speeds and limits.

## Disclaimer

This project is not affiliated with Google. It relies on the unofficial `google-colab-cli`, and Colab usage is subject to Google's terms and compute unit billing. The Inkling-2-Mini model and the prebuilt llama.cpp archives on Hugging Face keep their own licenses. The MIT license below covers only the scripts in this repository.

## License

MIT
