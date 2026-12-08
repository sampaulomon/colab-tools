# Qwen4-35B-A3B on Colab (L4 or T4)

One deployment for both runtimes: the same prebuilt llama.cpp archive (sm_75 + sm_89), the same model files, and per-GPU settings chosen at start time. No rebuild is needed when switching between an L4 and a T4.

Model repo: `unsloth/Qwen4-35B-A3B-GGUF`. The quant is two files: shard 1 holds the weights, shard 2 holds only the n-gram embedding table (the "engram"). The engram is read from disk on demand (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`), so it costs SSD space, not RAM or VRAM. That is what makes this model runnable on a Colab box.

## Usage

```bash
./l4/qwen4/start.sh              # default GPU=L4; bills a session
GPU=T4 ./l4/qwen4/start.sh       # same scripts, T4 profile
./l4/qwen4/check.sh
./l4/qwen4/bench.sh              # coding prompt, prints one JSON line per run
./l4/qwen4/sweep.sh              # N_CPU_MOE ladder until the server loads
./l4/qwen4/stop.sh

State lives in `/tmp/qwen4-state-${SESSION}`, so `check.sh`, `bench.sh` and `stop.sh` follow whichever quant and GPU the last `start.sh` used. Ports default to 8092, beside the Inkling deployment on 8090. Logs go to `$LOGDIR` (default `/tmp/qwen4-logs`), never into the repo. `start.sh` runs the downloads and the server under `nohup` on the runtime and polls them with short `colab exec` calls, so a dropped exec connection does not kill bring-up; re-running it skips finished steps. Both tunnels are health-checked before a script reports success. `stop.sh` closes both tunnels and stops the session; `KEEP_SESSION=1 ./l4/qwen4/stop.sh` keeps the session and only stops `llama-server` and Studio on it.

One binary covers both machines: the existing combined sm_75 + sm_89 archive (`$HF_REPO/llama-server-multi.tar.gz`). Switching GPUs is a `GPU=` prefix, never a rebuild. `start.sh` checks `llama-server --help` for `--ple` before launching, so an archive older than Qwen4 support fails with `BINARY_TOO_OLD` instead of a CUDA error at load time.

## Unsloth Studio

`unsloth.sh` serves the model through Unsloth Studio with Unsloth's default parameters instead of `llama-server`. It runs on an existing session (it never creates one):

```bash
SESSION=qwen4-l4 ./l4/qwen4/unsloth.sh
```

- Starts Studio on the runtime under `nohup` (with `UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1`) if `/api/health` is down, opens a health-checked `nohup ssh -L` tunnel to local `UNSLOTH_PORT` (default 8888), then sends the model load under `nohup` (log `$LOGDIR/unsloth-load-$SESSION.log`) and waits until Studio reports the model loaded. It skips the load if a model is already loaded or a load is in flight. `NO_WAIT=1` returns right after the request.
- Needs `UNSLOTH_STUDIO_API_KEY` in your shell (for example in `~/.zshrc`). It must be a full Studio key starting with `sk-unsloth-`; anything else is parsed as a session token and fails with `Invalid token payload`. The key stays local and is never written to the runtime or the repo.
- Studio refuses model loads over an API key unless it was started with `UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1`.
- `UNSLOTH_MODEL` overrides the model (default `$MODEL_REPO:$QUANT`). Re-running the script reopens a dropped tunnel.
- `check.sh` reports both servers, both tunnels and, when the key is set, the Studio load state. `stop.sh` closes the 8888 tunnel too.

## Quants

| Quant | Weights (shard 1) | Engram (shard 2) | Total |
|---|---|---|---|
| `UD-Q8_K_XL` | 40.53 GB | 21.76 GB (Q8_0) | 62.29 GB |
| `UD-Q4_K_XL` | 24.72 GB | 11.52 GB (IQ4_NL) | 36.24 GB |

`QUANT=UD-Q8_K_XL ./l4/qwen4/start.sh` selects the other one. The download skips shard 2 and takes the matching table from the `engram/` folder instead, passed through `--ple`; that lets a smaller table be swapped in without re-downloading weights (`ENGRAM=Q5_1`, `Q8_0`, `BF16` or `IQ4_NL`).

Unsloth's own guidance puts Q8 at about 41 GB of RAM+VRAM and Q4_K_XL at 21-25 GB. Neither fits an L4's 23 GB of VRAM, so both are weight-offloaded with `--n-cpu-moe`: the MoE experts live in system RAM and stream to the GPU per token. The engram stays on SSD either way.

## Per-GPU profiles

| Setting | L4 | T4 |
|---|---|---|
| VRAM | 23,034 MiB | 15,360 MiB |
| CPU cores | 2 | 2 |
| `N_CPU_MOE` (Q4) | 2 | 5 |
| `CTX` (Q4) | 100000 | 40000 |
| KV cache | q8_0 | f16 |

T4 values are inherited defaults, not measured for Qwen4. `sweep.sh` finds the smallest `N_CPU_MOE` that loads on either machine.

## Benchmark

```bash
./l4/qwen4/bench.sh                      # coding prompt, thinking mode
PROMPT=data/moby-75k.txt ./l4/qwen4/bench.sh
THINKING=off ./l4/qwen4/bench.sh         # non-thinking sampling
```

`bench.sh` posts to `/completion` with the configured samplers (thinking: `temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`) and `cache_prompt=false`. It waits for the HTTP response locally, then reads the load counters over the exec channel in a separate short call. `THINKING=off` sends the non-thinking samplers instead (`temp=0.7`, `top_p=0.8`, `presence_penalty=1.5`). It prints one JSON line per run: prompt tokens, prompt tok/s, generated tokens, generation tok/s, accepted draft tokens, peak RSS, free VRAM. Runs land in `$LOGDIR/qwen4-l4-bench.jsonl`.

Sampling is sent per request rather than left to the server defaults, so a run never silently changes output length between quants; throughput comparisons need equal token counts, which the JSON gives you.

### Results: Unsloth Studio, Q4_K_XL on L4 (2026-12-09)

Measured against the Studio-served model through the 8888 tunnel, streaming chat completions at `temperature=0`, `max_tokens=256`, prompt `data/code-slice.txt` (37,199 tokens). Studio runs Qwen4 in thinking mode, so every generated token is a reasoning token. Unlike `bench.sh`, which targets `llama-server`, this path exercises Studio's own inference stack and its prompt cache.

| Run | Cached prompt tokens | TTFT | Generation tok/s | Wall |
|---|---|---|---|---|
| Cold | 0 / 37,199 | ~259 s (prefill) | ~1 | 261.5 s |
| Cached 1 | 37,195 / 37,199 | 1.51 s | 40.0 | 7.9 s |
| Cached 2 | 37,195 / 37,199 | 0.42 s | 46.0 | 6.0 s |

Takeaways: generation is 40-46 tok/s on the L4 with the default Studio configuration; a cold 37K-token prefill costs about 143 tok/s (~4.3 min) and is only paid once, after which Studio caches the prompt and TTFT drops under 2 s. Repeated long prompts are therefore cheap; only the first pays full prefill.

## Deploying Q8 on an L4

Expect it not to fit. Shard 1 alone is 40.53 GB against 23 GB of VRAM and about 13 GB of usable system RAM on the standard shape (measured on a T4 box: `MemTotal` 12.7 GiB), so even the largest expert offload leaves resident weights above what the machine has. `start.sh` reports `SERVER_DIED` with the tail of `/content/server.log`; that log names the buffer that failed. Two levers before giving up:

- `HIGH_MEM=1` requests the high-RAM shape (needs Pro or Pro+; the L4 shape itself ignores the flag).
- `N_CPU_MOE=8 ENGRAM=IQ4_NL` keeps fewer layers resident and swaps the 21.76 GB table for the 11.52 GB IQ4_NL one. Unsloth measured that swap as raising mean KLD by about 33% on UD-Q8_K_XL, so it is a quality trade, not a free win.

The Q8 run exists to record where it fails. Q4_K_XL is the config that gets benchmarked, but its weights are still 24.72 GB, more than the L4's VRAM: start it with `N_CPU_MOE=2` and use `sweep.sh` to find the smallest value that loads rather than trusting the Inkling default of 0.

## Notes

- Qwen4 support landed in mainline llama.cpp in ggml-org/llama.cpp#33626, and `--ple` in #31185. `l4/build.sh` clones `master`, so the existing combined archive carries both once rebuilt. Verify with `colab exec` on `llama-server --help | grep ple` before starting.
- `-ngl 99` plus `--n-cpu-moe` is how the weights split; the flag order in `t4/start.sh` is unchanged, only the extra engram and offload flags are new.
- Prompt processing is memory bound on this architecture: expect figures near the Inkling L4 numbers (about 800 tok/s on Q4 without offload) to drop once experts stream from RAM.
