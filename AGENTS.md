# Agent instructions

- T4 scripts live in `t4/` and are plain bash (`env.sh`, `start.sh`, `check.sh`, `stop.sh`). Shared settings live only in `t4/env.sh`; do not duplicate defaults elsewhere.
- Do not commit secrets, tokens or personal paths. Use `$HOME` and environment overrides.
- Do not write logs or run output into this repo. `logs/` and `*.log` are git-ignored.
- `colab exec` drops long connections: keep calls short and poll the server over HTTP.
- Keep `N_CPU_MOE` in `t4/env.sh` in sync with the table in `RESEARCH.md`.
- Keep user-facing text free of em dashes.
- Verify script changes with `bash -n <file>`; running `t4/start.sh` creates a billed Colab session, so only do it when asked.
