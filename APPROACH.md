# Approach: running Inkling-2-Mini on Colab (llama.cpp, CUDA, speculative decoding)

This is the distilled approach that produced the final configuration in this repository. It is written for a coding-focused model, so it favors the reasoning over the numbers: why each tool was chosen, what each measurement ruled out, and what the resulting defaults are. All measured numbers come from a single run unless a table says otherwise, so treat gaps under about 5% as noise.

Repo: this is `colab-tools`, a small set of scripts and docs. The working agreement comes from `AGENTS.md`: plain bash in `t4/`, shared defaults only in `t4/env.sh`, no secrets or personal paths committed, nothing logged in the repo, and no em dashes in user-facing text.

## 1. Goal and constraint

Serve Inkling-2-Mini locally on a free/cheap Google Colab GPU and reach it through a local SSH tunnel, through an OpenAI compatible API. The workload is coding: a Swift coding prompt, long-document reading (Moby Dick at roughly 75k tokens), and structured essay generation. Hence coding-focused, not generic chat.

The constraint that shaped everything: Colab has no cheap high-memory GPU. A T4 has 15 GB VRAM; an L4 has 23,034 MiB usable. A 17.6 GB Q4_K_XL model does not fit a T4 with any comfortable headroom, so the T4 defaults use the largest expert-offload that still loads (`N_CPU_MOE=5`), while the L4 defaults put the whole model on the GPU and trade context length for decode speed.

Two scripts cover the whole lifecycle (`t4/start.sh`, `t4/stop.sh`, `t4/check.sh`, with `l4/` as a thin wrapper): create the Colab session if missing, download the binary archive and model, start `llama-server`, open a tunnel, and poll `/v1/models` until it answers. `l4/build.sh` is the one-time archive build.

## 2. Hardware and runtime

| Component | Choice | Why |
|---|---|---|
| GPU | T4 (15 GB) for the small default; L4 (23,034 MiB) for the serious path | T4 cannot hold a Q4 model in full; L4 can and is the default for long context. |
| Session | One session per machine, `inkling` (T4) / `inkling-l4` (L4) | One slot is the right default. `NP=2` was tested and made things worse. |
| Runtime | `google-colab-cli` (unofficial `colab`), one SSH tunnel per session | Drives session create/stop, runs the server, opens the tunnel. |
| Billing | T4 at about 1.32 compute units per hour, single-slot | Running a server for long stretches is the dominant cost; the single slot keeps it at the floor. |

The CLI is unofficial; Google terms and compute unit billing still apply. The tunnel is `ssh -N -L` through `colab ssh`.

## 3. CUDA build (llama.cpp)

The binary is built once by `l4/build.sh`, then reused. Neither `t4/start.sh` nor `l4/start.sh` rebuilds it.

- Upstream: `ggml-org/llama.cpp`.
- CMake flags: `-DGGML_CUDA=ON`, `-DCMAKE_CUDA_ARCHITECTURES="75;89"`, `-DLLAMA_CURL=OFF`.
- Target: `llama-server` (not the full `llama.cpp` binary).
- Packaging: `tar -czf /content/$ARCHIVE llama-server *.so*`, where `$ARCHIVE` is `llama-server-multi.tar.gz` (sm_75+sm_89) or `llama-server-t4.tar.gz` (sm_75 only). The `.so` files are shipped because `llama-server` is a thin launcher.
- Build time: about 80 minutes on a T4 (2 cores). This is why it is a one-time step.
- Upload: `huggingface_hub` CLI, `hf upload $HF_REPO ...`. The token is read from `HF_TOKEN` and is never committed.

Why `75;89`: sm_75 is the T4, sm_89 is the L4. `-DLLAMA_CURL=OFF` drops a dependency that is not needed at runtime. `-DGGML_CUDA=ON` is the only GPU flag that matters; the rest is CPU-side.

## 4. Model and server

The model is `Inkling-2-Mini` UD-Q4_K_XL (17.6 GB). The command line, exactly as started:

```
/content/bin/llama-server \
  -m /content/models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --host 127.0.0.1 --port 8090 -ngl 99 -fa on \
  --n-cpu-moe 0 -c 100000 -np 1 \
  -ctk q8_0 -ctv q8_0 \
  -t 12 -tb 12 -b 2048 -ub 1024 \
  --model-draft /content/models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 8
```

The essentials:

- `-ngl 99`: keep 99 layers on the GPU.
- `-fa on`: flash attention, required for long context.
- `--n-cpu-moe 0`: on the L4, every expert is on the GPU. On the T4 this is set to 5 (see below).
- `-c 100000`: 100,000 context. This is the measured ceiling.
- `-np 1`: single slot. Two slots was tested and made aggregate throughput worse (see section 8).
- `-ctk/-ctv q8_0`: a quantized KV cache. On the L4 this is what makes 100k context fit alongside the drafter.
- `-b 2048 -ub 1024`: batch and microbatch. `UBATCH=1024` was the sweet spot for long prompts; 512 was slower, 1024 was best in the long-prompt runs.
- `--spec-type draft-dspark --spec-draft-n-max 8`: speculative decoding with the drafter (see section 5).

## 5. Speculative decoding (dspark)

This is the single largest lever and the reason the L4 configuration wins.

What it is: a small draft model (`dspark-Inkling-2-Mini-Q8_0.gguf`, Q8_0) proposes a sequence of tokens; the target (UD-Q4_K_XL) verifies the proposal and accepts the correct prefix. In llama.cpp this is `--spec-type draft-dspark` with a separate draft model, bounded by `--spec-draft-n-max N`.

Why this and not vanilla single-shot:

- Without a drafter, the same prompt runs at about 30 tok/s generation.
- With the drafter, 69.4 tok/s at N=8 (single-slice measurement), 68.0 tok/s at 100k context.
- Acceptance is about 90%, which is why the drafter is cheap: the accepted prefix is long enough to amortize the draft cost.

How the N was chosen. One run per row, Swift coding prompt, 256 generated tokens:

| N | Generation | Acceptance | Prompt tok/s |
|---|---|---|---|
| none | 35.2 | n/a | 768 |
| 4 | 54.9 | 94% | 795 |
| 8 | 69.4 | 90% | 801 |
| 12 | 68.3 | 90% | 787 |
| 16 | 68.4 | 90% | 793 |

N=8, 12 and 16 are within noise (69.4 vs 68.3 vs 68.4). N=4 is clearly slower. N=8 is the default because it is the smallest config on the plateau.

Context ceiling. With the drafter on:

| Context (N=8) | Generation | VRAM | Outcome |
|---|---|---|---|
| 80000 | 69.4 | not read | works |
| 100000 | 68.0 | 22,270 to 22,376 MiB (200 to 300 free) | works, ceiling |
| 110000 | none | n/a | `CUDA error: the resource allocation failed` in `cublas_handle` on the first request |

120000 and 160000 were never tried because 110000 already fails. Without the drafter, 200000 context worked at about 30 tok/s on code, because no draft model and no acceptance bookkeeping sit in the VRAM.

## 6. KV cache and quants

- The KV cache is `q8_0` on the L4 (`CACHE_K`/`CACHE_V`). On the T4 (no drafter, no flash-attention constraints) the default is `f16`.
- q8_0 halves KV memory, which is what buys the 100k ceiling. f16 with the drafter does not fit.
- The target is UD-Q4_K_XL (17.6 GB). The drafter is Q8_0 (small, cheap, high acceptance).
- Alternatives not run: UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL on the L4 (would trade acceptance for memory but were not measured).

## 7. Prompts and benchmarks

The repo ships three data families, all committed (public-domain or otherwise non-sensitive):

- `data/moby-75k.txt`: the full ~75k-token Moby Dick prompt. `data/moby-slice1/2/3.txt` split it for per-slice measurement (5167/4775/4986 lines each).
- `data/code-slice.txt`: a ~3,093-line Swift prompt, the coding workload.
- `data/tardigrade-essay.txt` (+ outline JSON): a structured essay prompt and its output.
- `data/gutenberg-79996.{html,txt}`: a Gutenberg long read (the `.txt` was found empty and is not used).

`scripts/bench.py` is the measurement harness. It reads `data/moby-75k.txt` and posts to `/completion` with `n_predict=64`, `temperature=0`, `cache_prompt=False`, then prints the timing JSON: `prompt_n`, `prompt_per_second`, `predicted_n`, `predicted_per_second`, `draft_n`, `draft_n_accepted`.

`scripts/gen_essay.py` is the structured generator. It outlines in batches of 30 titles against a word budget, caches the outline in `data/tardigrade-essay.txt.outline.json`, then generates each section at `max_tokens=SECTION_WORDS*2` with retries and a resumable marker (`\n## ` in the output). It resumes from where it stopped.

A note on what is in the committed logs: none. Logs live in `logs/` (git-ignored), which is the only place the real prompt bodies and full server output appear. See section 11.

## 8. How the final configuration was reached

This is the distilled reasoning chain, in order. Each step rules out a branch.

1. **T4 first.** Q8_K_XL does not fit a T4. The question is which expert layers can still sit on CPU. Sweep N_CPU_MOE at `CTX=4096`: 12 (3.6), 9 (5.1), 7 (7.4), 6 (9.8), 5 (11.8), 4 (OOM), 0 (OOM). Best is 5: the smallest value that still loads. Keep `NP=1` (single slot clearly helps; 4 slots is worse).
2. **Then the T4/L4 drift.** The T4 default context (4096) is far below the L4 default. The task then split the repo into `t4/` and `l4/`, keeping both defaults in `t4/env.sh` and `l4/env.sh` and synced.
3. **Move to L4 and quants.** L4 has 23,034 MiB VRAM. Start with the largest model that fits, UD-Q8_K_XL (22.87 GB). Long-prompt runs at `CTX=80000`: `UBATCH=1024` at N=5 is the best (462.1 prompt tps, 358 MiB free). Default: `CTX=80000`, `N_CPU_MOE=5`, `UBATCH=1024`.
4. **Switch to Q4_K_XL + drafter.** Q4_K_XL (17.6 GB) frees ~5 GB of VRAM. Combined with the dspark drafter and `NP=1`, 100k context fits. The drafter is the biggest lever on the table: 30 tok/s -> 69.4 tok/s.
5. **Pick the N by a one-run-per-row sweep.** 4/8/12/16 all measure 54.9-69.4; N=8 is on the plateau and is the smallest such N. Default `SPEC_N_MAX=8`.
6. **Find the context ceiling.** 100000 fits (68.0, ~22,270 MiB). 110000 fails with a CUDA allocation error. 120000/160000 are not tried. The drafter ceiling is 100k.
7. **Check the negative branch.** NP=2 was tested and made things worse (aggregate 25.5, 0.55 tok/s req1). Keep `NP=1`.
8. **Drop the drafter for the absolute-largest context.** Without a drafter, 200000 fits at ~30 tok/s. Noted, but not the default.
9. **Clean up.** Remove the inline fallbacks in `t4/start.sh` (all defaults live in one place), strip the real provider token out of the committed tree, and write this approach doc plus the README matrix.

The one thing not fully measured: `UBATCH=2048` at N=5 and other N at this context. With ~360 MiB free, they probably OOM. The current defaults are not known to be globally optimal; they are the best values found in a single run per cell.

## 9. Operational pitfalls

These are the failure modes that actually occurred and are worth knowing:

- `colab exec` drops long calls ("Connection was lost"). Short calls (about 30 s timeout) plus HTTP polling for readiness is the only reliable pattern. Readiness = `/v1/models` returns 200; the tunnel pid is echoed by `t4/start.sh`.
- One early L4 probe returned HTTP 503 (temporary capacity); a later allocation succeeded. Retry, do not treat as fatal.
- A 110000-context drafter load fails the first request with a CUDA allocation error. Do not raise the context to compensate for speed; lowering the drafter or the context is the fix.
- Stale shell variables in the persistent working shell mask config changes. A leftover `CTX=80000` from an earlier session silently overrode the `l4/env.sh` default of 100000. Always verify a fresh `bash -c '. l4/env.sh; echo $CTX'` in a clean environment.
- `AGENTS.md` requires `bash -n` on shell script changes and `swiftlint` is not applicable here (no Swift).

## 10. Reproduce

Prereqs: `google-colab-cli` (unofficial, `uv tool install google-colab-cli`, run `colab login` once), an SSH key (default `~/.ssh/id_ed25519_colab`), `curl`, `jq`, `hf` (Hugging Face CLI, for the one-time archive upload).

```bash
# one-time archive build (do not run unless you mean to)
./l4/build.sh                    # builds sm_75+sm_89 archive and uploads it

# start the L4 server (the serious path)
./l4/start.sh                    # creates session, fetches model/archive, starts server, opens tunnel

# check state
./l4/check.sh                    # session, server, tunnel

# measure
python scripts/bench.py          # posts a 75k-token prompt and prints the timing JSON

# structured generation
python scripts/gen_essay.py      # outlines then generates, resumable

# stop
./l4/stop.sh                     # closes the tunnel and stops the session
```

T4 scripts are in `t4/` and work the same way. The T4 default is more conservative (N_CPU_MOE=5, CTX=80000, no drafter).

## 11. Secrets and cleanup

The one real secret that must never appear in the repo is the Hugging Face token. It is used by `l4/build.sh` and is read from `HF_TOKEN` (via the `hf` CLI). It was, at one time, written to `logs/l4-build.log` (git-ignored). Recommend rotation of that token. Logs are git-ignored (`logs/`, `*.log`), so nothing with a token can be committed by accident, but the file on disk still contains it.

Other identifiers and paths that do appear in logs but are never committed: session names (`inkling`, `inkling-l4`), tunnel pids, `/content/...` runtime paths. These are local to the user's machine and are not secrets, but they are stripped from any sample committed in this repository. See `samples/`.

## 12. What is not measured

Honesty about the open questions:

- `UBATCH=2048` at N=5, and the Q4 alternatives (UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL), were not run.
- 120k/160k context with the drafter is not known; 110k fails and the safe fix is to drop the drafter or the context, not to push further.
- No benchmark has been run against the Swift coding prompt at `CTX=100000` with the exact `NP=1` settings (the 100k measurement came from the earlier default).
- The T4 numbers (N_CPU_MOE=5) are single runs; gaps are indicative.
- Prompt and generation throughput are not measured for every cell of the matrix; the matrix in `README.md` shows the cells that are real.
