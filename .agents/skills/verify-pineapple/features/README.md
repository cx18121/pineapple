# Pineapple verification map

This directory is the maintained source for verifying the user-facing behavior of Pineapple. Read this index before driving any surface, then follow the matching feature recipe.

## Baseline preconditions

- Work inside `/Users/charliexue/Projects/personal/pineapple` with `uv` installed and dependencies synced (`uv sync`).
- Pick a unique `RUN_ID` per run (`RUN_ID="run-$(date +%s)-$$"`).
- Launch an isolated server with `control-pineapple start --run-id "$RUN_ID" --backend mock` (or `--backend vllm --vllm-url ... --model ...` for live LLM journeys).
- Run `control-pineapple doctor --run-id "$RUN_ID"` and require `"healthy": true`.
- Never drive an instance not started by this verification run.
- Never run two live (non-`--dry-run`) macOS desktop sessions concurrently.

## Driving conventions

- Invoke all lifecycle and verification drives through `.agents/skills/verify-pineapple/scripts/control-pineapple` (referred to below as `control-pineapple`).
- Keep quoted prompts and flags literal.
- Store every proof artifact under `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/`.
- Run `control-pineapple stop --run-id "$RUN_ID"` after every run, including failed runs. Cleanup must never delete `artifacts/verify-$RUN_ID/`.

## Proof and skip reporting

- Capture both the action and the resulting state, not just a return code.
- Browser proof includes the JSON report (`dom_metrics`, `hits`, `misses`, `reaction_p50_ms`, `bytes_sent_kb`, `tile_delta_packets`, `spinner_turns`, `idle_bytes_sent`), stdout, stderr, and exit code.
- macOS dry-run proof includes `mac_dry_check.json` (`mouse_unchanged: true`, `any_executed: false`) plus the copied `mac_run/` directory (`trace.jsonl`, `summary.json`, and `frames/step_NNN_click.jpg`).
- CLI proof (`capture.py`, `bench.py`) includes the exact command, stdout, stderr, exit code, and generated JSON report.
- Report any feature that requires `--backend vllm` when only `mock` is available as an unmet precondition failure or explicit skip — never weaken a journey to pass on `mock`.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with control-pineapple` starts with `Preconditions:` and pairs each action with an exact command and observable result.
4. `Gotchas` lists real traps that can waste or invalidate a verification run.

## Features

- [Browser moving-target stream](./browser-moving-target.md) verifies live Chromium CDP capture, binary `32x32` tile-delta streaming, click accuracy, in-DOM reaction timing, and zero-byte idle behavior.
- [Browser workflow and CDP network settle](./browser-workflow-settle.md) verifies event-driven CDP navigation/XHR settling on a `600 ms` loading spinner, multi-step form/modal completion, and turn-based vs streaming comparison.
- [macOS live desktop stream](./mac-desktop-stream.md) verifies native `ScreenCaptureKit` capture, Retina coordinate mapping, safe `--dry-run` behavior, `trace.jsonl` + crosshair frame telemetry, and live mouse-takeover stopping.
- [Trajectory analyzer and server profiler](./trace-and-profile.md) verifies `capture.py` dirty-tile statistics and `bench.py` multi-turn SSE concurrency profiling.
