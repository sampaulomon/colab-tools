# Research notes

Model: Inkling-2-Mini UD-Q4_K_XL (17.6 GB). Runtime: Colab T4 (15 GB VRAM), `-c 4096`, `-ngl 99`. The T4 table below was measured at 4096 context; the script default is now `CTX=80000`, so T4 numbers at that context are untested.

## T4: expert layers kept on CPU (`--n-cpu-moe`)

| N_CPU_MOE | Result |
|---|---|
| 12 (4 slots) | about 3.6 tok/s |
| 9 (`-np 1`) | about 5.1 tok/s |
| 7 | about 7.4 tok/s |
| 6 | about 9.8 tok/s |
| 5 | about 11.8 tok/s |
| 4 | OOM, compute buffers |
| 0 | OOM, model buffer |

Best value is 5, the lowest that loads. Settings 1 to 3 were not tested because 4 already fails. Single slot (`-np 1`) helps over 4 slots.

## L4

Runtime: Colab L4 (23,034 MiB VRAM), UD-Q8_K_XL (22.87 GB), `-ngl 99`, `-np 1`. The combined sm_75+sm_89 archive is built by `l4/build.sh` (`CMAKE_CUDA_ARCHITECTURES="75;89"`; the T4 build took about 80 minutes on 2 cores).

Short-prompt runs at `-c 4096` (26-token prompt, 256 generated tokens):

| N_CPU_MOE | Generation | Free VRAM |
|---|---|---|
| 5 | 25.0 tok/s | not measured |
| 4 | 26.3 tok/s | 2,808 MiB |

Long-prompt runs at `-c 80000` (about 60,000 token prompt, no OOM). Prompt tok/s is the real prompt-processing rate; the short-prompt figure of about 45 tok/s is not representative.

| N_CPU_MOE | UBATCH | Prompt tok/s | Generation tok/s | Free VRAM |
|---|---|---|---|---|
| 5 | 512 | 362.3 | 19.1 | 914 MiB |
| 4 | 512 | 394.7 | 20.3 | 366 MiB |
| 5 | 1024 | 462.1 | 19.2 | 358 MiB |

- Chosen defaults: `CTX=80000`, `N_CPU_MOE=5`, `BATCH=2048`, `UBATCH=1024`. Raising `UBATCH` helped prompt speed more than lowering N, and both cost about the same VRAM.
- Not tested: `UBATCH=2048` at N=5, `UBATCH=1024` at N=4, N=3 at 80000. With about 360 MiB free they will probably OOM.
- Each figure is a single run on one prompt, so the gaps are indicative, not precise.
- Q4_K_XL with the dspark drafter is now the default; see the next section. Not run yet: UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL.
- One early probe returned HTTP 503 (temporary capacity); later allocations succeeded.
- CPU count and compute unit price were not measured.

## Operational

- `colab exec` often drops with "Connection was lost" during long calls or while the server loads. Use short exec calls (about 30 s timeout) and poll the server over HTTP instead.
- The T4 session costs about 1.32 compute units per hour.

## L4 test plan

Superseded by the Q4_K_XL results below. The remaining quants (UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL) were not run.

## L4: Q4_K_XL with speculative decoding

Runtime: Colab L4 (23,034 MiB VRAM), UD-Q4_K_XL, `dspark-Inkling-2-Mini-Q8_0.gguf` drafter, `--spec-type draft-dspark`, `-ngl 99`, `--n-cpu-moe 0`, `-np 1`, q8_0 KV cache, `-b 2048 -ub 1024`. Prompt: a Swift coding prompt, one run per row.

| Drafter | Draft length (N) | Generation tok/s | Acceptance | Prompt tok/s |
|---|---|---|---|---|
| none | n/a | 35.2 | n/a | 768 |
| yes | 4 | 54.9 | 94% | 795 |
| yes | 8 | 69.4 | 90% | 801 |
| yes | 12 | 68.3 | 90% | 787 |
| yes | 16 | 68.4 | 90% | 793 |

N=8, 12 and 16 are within noise, so `SPEC_N_MAX=8` is the default.

| Context (N=8) | Generation tok/s | VRAM used | Result |
|---|---|---|---|
| 80000 | 69.4 | not read | works |
| 100000 | 68.0 | 22,270 to 22,376 MiB, about 200 to 300 MiB free | works, ceiling |
| 110000 | none | n/a | `CUDA error: the resource allocation failed` in `cublas_handle` on the first request |

- 120000 and 160000 were not tried because 110000 already fails. Without the drafter, 200000 context fit earlier at about 35 tok/s on code.
- Each figure is a single run, so small gaps are indicative only.

## See also

- `APPROACH.md`: the distilled reasoning behind these numbers (repository setup, CUDA build, dspark/speculative decoding, KV cache, and the full reasoning chain that produced the defaults).
- `samples/`: sanitized samples of the drafter, no-drafter and start-sequence logs, with every secret and session identifier stripped.
