# Trajectory analyzer and server profiler

Trajectory analyzer (`benchmarks/capture.py`) pulls real desktop trajectories and reports per-action `32x32` dirty-tile statistics, while server profiler (`benchmarks/bench.py`) runs multi-turn SSE concurrency sweeps, SGLang `/start_profile` kernel breakdowns, and isolated CPU multimodal preprocessing benchmarks.

## Sub-features

- `tp-analyze-local` computes `dirty_p50`, `dirty_p90`, `dirty_mean`, and `by_prev_action` breakdowns for any local trajectory folder using `pineapple.protocol.compute_dirty_tiles` and emits a JSON array of trajectory reports.
- `tp-server-sweep` replays a multi-turn screenshot trace against an OpenAI-compatible `/v1/chat/completions` SSE endpoint with unique per-worker `8x8` JPEG corner nonces and staggered starts.
- `tp-sglang-trace` triggers SGLang `/start_profile` and `/stop_profile` (using `--admin-key` or `SGLANG_ADMIN_API_KEY`) and ranks top GPU kernels.
- `tp-cpu-preprocess` times PIL JPEG decode and HuggingFace `AutoProcessor` across `1, 10, 28` images.

## How to get to it (user POV)

- Analyze local traces: `uv run python benchmarks/capture.py --analyze traces/<trajectory_dir>`
- Pull and analyze a HuggingFace trajectory: `uv run python benchmarks/capture.py --pull <traj_id>`
- Profile an OpenAI-compatible server: `uv run python benchmarks/bench.py server --base-url <url> --model <model> --frames-dir traces/<dir> --concurrency 1 8 16 32 64 128 --out <file>`
- Profile SGLang kernels: `uv run python benchmarks/bench.py trace --base-url <url> --model <model> --frames-dir traces/<dir> [--admin-key <key>]`
- Profile CPU preprocessing (requires `--extra gpu`): `uv run python benchmarks/bench.py preprocess --model <model> --frames-dir traces/<dir>`

## Driving it with control-pineapple

Preconditions:

- Working directory is `/Users/charliexue/Projects/personal/pineapple` with `uv sync` complete.
- At least one local trajectory directory exists under `traces/` (for example `traces/chrome-2-e31830af` or `traces/libreoffice-calc-23-51e8017a`). If absent, pull one first with `uv run python benchmarks/capture.py --pull chrome-2-e31830af`.

- **Analyze a local trajectory.** Run `uv run python benchmarks/capture.py --analyze traces/chrome-2-e31830af > "artifacts/verify-$RUN_ID/trace_stats.json"`. Exit code is `0`, and `trace_stats.json` parses as a non-empty JSON array whose `[0]` element contains `frames`, `resolution`, `dirty_p50`, `dirty_p90`, `dirty_mean`, and `by_prev_action`.
- **Verify `benchmarks/bench.py server` against an OpenAI SSE endpoint.** Against a running vLLM or SGLang server (or an ephemeral local mock SSE HTTP server when verifying CLI wiring offline), run `uv run python benchmarks/bench.py server --base-url "$API_URL" --model "$MODEL" --frames-dir traces/libreoffice-calc-23-51e8017a --steps 3 --concurrency 1 4 --pause-ms 20 --out "artifacts/verify-$RUN_ID/bench_server.json"`. Exit code is `0`, and `runs` contains both `concurrency: 1` and `concurrency: 4` entries, each with `errors == 0`, `ttft_p50_ms`, `decode_p50_ms`, and `max_payload_mb`.
- **Skip disclosure for GPU/SGLang-only subcommands.** Report `tp-sglang-trace` as `verified-unreachable` without a running SGLang server configured with `SGLANG_ADMIN_API_KEY`, and `tp-cpu-preprocess` as `verified-unreachable` unless the optional `[gpu]` extra (`torch`, `transformers`) is installed.
- **Proof.** Retain `artifacts/verify-$RUN_ID/trace_stats.json` and `artifacts/verify-$RUN_ID/bench_server.json` with exact commands and exit codes.

## Gotchas

- Never rename `bench.py` back to `profile.py`: that filename shadows Python's stdlib `profile` module imported by `torch._dynamo` and crashes `transformers` imports.
- `bench.py trace` requires SGLang started with `SGLANG_ADMIN_API_KEY`; pass `--admin-key` or export `SGLANG_ADMIN_API_KEY` in the client environment, otherwise SGLang returns HTTP `403`.
- `bench.py preprocess` requires the optional `[gpu]` dependency group (`torch`, `torchvision`, `transformers`, `accelerate`), which is not installed by plain `uv sync`.
- Passing identical raw images across concurrent workers causes fake cross-user ViT embedding cache hits; `bench.py` stamps a unique `8x8` corner block per worker to prevent collisions under JPEG `q=90`.
