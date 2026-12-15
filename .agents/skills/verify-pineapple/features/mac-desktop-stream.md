# macOS live desktop stream

macOS live desktop stream captures the host macOS display with Apple's native `ScreenCaptureKit` (`.mac_helper`), streams `32x32` tile deltas to `server.py`, maps `0..1000` model coordinates to scaled Retina logical points, writes full per-step traces and crosshair-annotated screenshots under `runs/`, and halts immediately when the user moves the physical mouse.

## Sub-features

- `mac-permissions-info` compiles `mac_helper.swift` into `.mac_helper` and verifies `screen_ok`, `ax_ok`, `cap_w`/`cap_h`, and Retina `logical_w`/`logical_h`.
- `mac-capture-speed` captures hardware-downscaled `1280x832` RGB frames via `SCStream` in under `15 ms` p50.
- `mac-dry-run-safe` streams real frames and writes full trace artifacts while skipping mouse and keyboard injection.
- `mac-telemetry-bundle` writes `trace.jsonl` (including `reasoning`, `raw_output`, `action_entropy`, `revisit_count`, `logical_xy`), `summary.json`, `frames/step_NNN.jpg`, and `frames/step_NNN_click.jpg`.
- `mac-human-takeover` aborts live control and sends `MSG_INTERRUPT` whenever the physical cursor moves more than `--takeover-px` (default `80 px`) away from the agent's last position.

## How to get to it (user POV)

- Safe dry-run: `uv run python mac_client.py --server-url ws://<host>:<port> --task "<goal>" --dry-run --max-steps 3`
- Live interactive desktop control: `uv run python mac_client.py --server-url ws://<host>:<port> --task "<goal>" --think-on-transition --max-steps 50`

## Driving it with control-pineapple

Preconditions:

- Host OS is macOS with `/usr/bin/swiftc` installed.
- Terminal has **Screen Recording** permission (`screen_ok: true`); live non-dry-run mode also requires **Accessibility** permission (`ax_ok: true`).
- Isolated server started via `control-pineapple start --run-id "$RUN_ID" --backend mock` (or `--backend vllm` for live reasoning/grounding traces).
- `control-pineapple doctor --run-id "$RUN_ID"` reports `"healthy": true` and `mac_desktop.screen_ok == true`.

- **Run safe macOS dry-run.** Execute `control-pineapple run-mac-dry --run-id "$RUN_ID" --task "Inspect live screen" -- --max-steps 3`. Exit code is `0` and stdout prints `mac_dry_check.json`.
- **Verify dry-run skipped input injection.** Inspect `artifacts/verify-$RUN_ID/mac_dry_check.json`. `mouse_unchanged` is `true`, `steps_logged` equals `3`, and `any_executed` is `false`.
- **Verify trace bundle and annotated frames.** Inspect `artifacts/verify-$RUN_ID/mac_run/summary.json`, `artifacts/verify-$RUN_ID/mac_run/trace.jsonl`, and `artifacts/verify-$RUN_ID/mac_run/frames/step_000_click.jpg`. `summary.json` shows `capture_p50_ms < 20` and `steps == 3`; each `trace.jsonl` line contains `frame_file`, `annotated_file`, `dirty_ratio`, `action`, `logical_xy`, `revisit_count`, and `action_entropy`; `step_000_click.jpg` exists and is readable.
- **Verify live S1/S2 reasoning and modifier-clean typing (vllm backend only).** With `--backend vllm`, run a 1-step `--dry-run` against a non-visible app prompt (`"Open Helium"`). Confirm `trace.jsonl` line 0 has non-empty `reasoning`, `thinking_used: true`, `escalation_reason: "initial_plan"`, and non-zero `action_entropy`.
- **Proof.** Retain `doctor.json`, `mac_dry_check.json`, `mac_dry.stdout.txt`, and `artifacts/verify-$RUN_ID/mac_run/` across `control-pineapple stop`.

## Gotchas

- `--dry-run` still opens `ScreenCaptureKit`, sends live screenshots over the WebSocket to `server.py`, and writes a real `runs/<ts>_<sid>/` folder. Keep sensitive windows off screen before running `--dry-run` against a remote GPU.
- Never run live (non-`--dry-run`) `mac_client.py` concurrently with another agent or while moving your mouse: the physical display is a shared singleton, and manual mouse motion >80 px triggers human takeover abort.
- macOS Retina displays may use scaled logical resolutions (such as `1710x1107` on a `2880x1864` panel). Always assert coordinates against `mac_desktop.logical_w` and `logical_h` reported by `INFO`, never hardcoded `1440x932`.
- After editing `mac_helper.swift`, `ensure_mac_helper()` recompiles `.mac_helper` automatically based on mtime; delete `.mac_helper` if testing a clean compile.
