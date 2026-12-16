# Pineapple verification map

This directory is the maintained source for verifying the user-facing behavior of Pineapple. Read this index before driving any surface, then follow the matching feature recipe.

## Baseline preconditions

- Work inside `/Users/charliexue/Projects/personal/pineapple` with `uv` installed and dependencies synced (`uv sync`).
- Pick a unique `RUN_ID` per run (`RUN_ID="run-$(date +%s)-$$"`).
- Launch an isolated local server with `control-pineapple start --run-id "$RUN_ID" --backend mock` (or `--backend vllm --vllm-url ... --model ...`, or `--backend vllm-inproc -- --spec-mode dflash2` on a GPU host), or target an explicit remote GPU server via `--ws-url ws://<host>:8765`.
- Run `control-pineapple doctor --run-id "$RUN_ID"` (with `--ws-url` in remote mode) and require `"healthy": true`.
- Never drive a local instance not started by this verification run, and never call `stop` against a remote server.
- Never run two live (non-`--dry-run`) macOS desktop sessions concurrently.

## Driving conventions

- Invoke all server lifecycle and client verification drives through `.agents/skills/verify-pineapple/scripts/control-pineapple` (referred to below as `control-pineapple`).
- Keep quoted prompts and flags literal.
- Store every proof artifact under `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/`.
- Run `control-pineapple stop --run-id "$RUN_ID"` after every local-server run, including failed runs. Cleanup must never delete `artifacts/verify-$RUN_ID/`.

## Proof and skip reporting

- Capture both the action and the resulting state, not just a return code.
- Browser proof includes the JSON report (`dom_metrics`, `steps`, `s1_steps`, `s2_steps`, `preemptions`, `result`, `bytes_sent_kb`, `tile_delta_packets`, `spinner_turns`, `idle_bytes_sent`), per-step `browser_<task>.trace.jsonl`, final screenshot JPEG (`browser_<task>_final.jpg`), stdout, stderr, and exit code.
- macOS dry-run proof includes `mac_dry_check.json` (`mouse_unchanged: true`, `any_executed: false`) plus the copied `mac_run/` directory (`trace.jsonl`, `summary.json`, and `frames/step_NNN_click.jpg`).
- CLI proof (`benchmarks/capture.py`, `benchmarks/bench.py`, `uv run pytest`) includes the exact command, stdout, stderr, exit code, and generated JSON/text report.
- Report any feature that requires a live `vllm` GPU endpoint when only `mock` is available as an unmet precondition failure or explicit skip — never weaken a journey to pass on `mock`.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with control-pineapple` starts with `Preconditions:` and pairs each action with an exact command and observable result.
4. `Gotchas` lists real traps that can waste or invalidate a verification run.

## Features

- [Browser moving-target stream](./browser-moving-target.md) verifies live Chromium CDP capture, binary `32x32` tile-delta streaming, click accuracy, in-DOM reaction timing, and motionless idle silence.
- [Browser workflow and CDP network settle](./browser-workflow-settle.md) verifies same-origin main-frame CDP settling on a `600 ms` loading spinner, multi-step form/modal completion, and turn-based comparison.
- [Browser reliability suite](./browser-reliability-suite.md) verifies multi-tab switching + pre-filled replacement (`multi_tab`), long scroll + hover menu (`scroll_hover`), pointer drag + slider (`drag_slider`), and async validation error + Unicode recovery (`error_recovery`).
- [Browser external URL and Aim Trainer](./browser-external-url.md) verifies unattended headless streaming on live external websites (`https://humanbenchmark.com/tests/aim`) in native `tool` S1/S2 mode and stateless `compact` speed mode without touching the host desktop.
- [macOS live desktop stream](./mac-desktop-stream.md) verifies native `ScreenCaptureKit` capture, `ENV_STATE` headers, Retina coordinate mapping, safe `--dry-run` behavior, `trace.jsonl` + crosshair frame telemetry, and global `Cmd+Shift+.` abort.
- [In-process vLLM V1 engine and `pytest` suite](./engine-and-tests.md) verifies `pineapple` CLI dispatch, deterministic `$0` `uv run pytest` coverage (`protocol`, `backend`, `browser`, `engine`), and `pineapple serve --backend vllm-inproc` (`AsyncLLM`, zero-copy RGB, `DFlash2`/`MTP`, `48K` rollover, `AsyncLLM.abort`).
- [Trajectory analyzer and server profiler](./trace-and-profile.md) verifies `benchmarks/capture.py` dirty-tile statistics and `benchmarks/bench.py` multi-turn SSE concurrency profiling.
