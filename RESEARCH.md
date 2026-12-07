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
- Not run yet: UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL. A smaller quant may fit with fewer expert layers on the CPU.
- One early probe returned HTTP 503 (temporary capacity); later allocations succeeded.
- CPU count and compute unit price were not measured.

## Operational

- `colab exec` often drops with "Connection was lost" during long calls or while the server loads. Use short exec calls (about 30 s timeout) and poll the server over HTTP instead.
- The T4 session costs about 1.32 compute units per hour.

## L4 test plan

Quant order, largest first: UD-Q8_K_XL (22.87 GB), UD-Q4_K_M (16.61), UD-IQ4_XS (15.73), UD-Q3_K_XL (13.63). Q8 does not fit fully on 24 GB. Q8 is done (see the L4 section). Next: Q4_K_M, IQ4_XS and Q3_K_XL at `CTX=80000`, starting with `N_CPU_MOE` low and raising it until the model loads.
