# Research notes

Model: Inkling-2-Mini UD-Q4_K_XL (17.6 GB). Runtime: Colab T4 (15 GB VRAM), `-c 4096`, `-ngl 99`.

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

- One probe allocated and reached READY, then was stopped. A later probe returned HTTP 503 (temporary capacity).
- CPU count and compute unit price were not measured.
- The T4 binary targets sm_75. An L4 needs a rebuild with `CMAKE_CUDA_ARCHITECTURES="75;89"`. The T4 build took about 80 minutes on 2 cores.
- Untested idea: with 24 GB VRAM, UD-Q4_K_XL may fit nearly fully on the GPU, so `N_CPU_MOE` could drop to 0 or close to it.

## Operational

- `colab exec` often drops with "Connection was lost" during long calls or while the server loads. Use short exec calls (about 30 s timeout) and poll the server over HTTP instead.
- The T4 session costs about 1.32 compute units per hour.

## L4 test plan

Quant order, largest first: UD-Q8_K_XL (22.87 GB), UD-Q4_K_M (16.61), UD-IQ4_XS (15.73), UD-Q3_K_XL (13.63). Q8 will not fit fully on 24 GB, so start with `N_CPU_MOE` near 5 and lower it until OOM. Run `l4/build.sh` once to create the combined archive (`CMAKE_CUDA_ARCHITECTURES="75;89"`).
