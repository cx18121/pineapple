# macOS live desktop stream

macOS live desktop stream captures the host macOS display with Apple's native `ScreenCaptureKit` (`.mac_helper`), streams `32x32` tile deltas and lightweight `MSG_ENV_STATE` active-app headers to `pineapple serve` (`rollover_token_limit=48000`), maps `0..1000` model coordinates to scaled Retina logical points, executes full mouse/keyboard/drag/hover/`open_app`/atomic-clipboard actions via `CGEvent`, preempts stale turns on `>=25%` screen jumps, writes full per-step traces and crosshair-annotated screenshots under `runs/`, and aborts cleanly mid-turn on the global **`Cmd+Shift+.`** hotkey.

## Sub-features

- `mac-permissions-info` compiles `src/pineapple/clients/mac_helper.swift` into repo-root `.mac_helper` (linking `AppKit`) and verifies `screen_ok`, `ax_ok`, `hotkey_ok`, `cap_w`/`cap_h`, and Retina `logical_w`/`logical_h`.
- `mac-env-state` reads live z-ordered `CGWindowListCopyWindowInfo` + regular-PID apps via `ENV_STATE` in under `1 ms` without `AXUIElement` tree walks and sends `MSG_ENV_STATE` before each frame.
- `mac-capture-speed` captures hardware-downscaled `1280x832` `32BGRA` frames via `SCStream` (converted to RGB in NumPy) in under `15 ms` p50.
- `mac-dry-run-safe` streams real frames and writes full trace artifacts while skipping `execute_action()`, animation settle polling, mid-turn preemption, and abort checks.
- `mac-actions-and-clipboard` supports `open_app`, `left_click`, `double_click`, `right_click`, `hover`, interpolated `drag`, `scroll`, `key`, compound `extra_actions`, and `type`/`type_at` with optional `replace` (`Cmd+A` + Backspace), `submit` (`Enter`), and atomic `NSPasteboard` save/restore paste for strings of length `>= 2`, newlines, or non-ASCII characters.
- `mac-global-abort-and-preempt` polls every `60 ms` while awaiting `ws.recv()` so `.listenOnly` `CGEventTap` **`Cmd+Shift+.`** stops immediately mid-`<think>`, and screen jumps `>= 0.25` after `0.25 s` (max 2/step) send `MSG_INTERRUPT` plus a fresh frame with monotonic `frame_id` matching (`preemptions` and `result` recorded in `summary.json`).

## How to get to it (user POV)

- Safe dry-run: `uv run pineapple mac --server-url ws://<host>:<port> --task "<goal>" --dry-run --max-steps 3`
- Live interactive desktop control (native `tool` mode recommended): `uv run pineapple mac --server-url ws://<host>:<port> --task "<goal>" --max-steps 40` (optional `--think-on-transition` forces S2 on `>=0.45` dirty jumps; press **`Cmd+Shift+.`** or `Ctrl+C` to abort)

## Driving it with control-pineapple

Preconditions:

- Host OS is macOS with `/usr/bin/swiftc` installed.
- Terminal has **Screen Recording** permission (`screen_ok: true`); live non-dry-run mode and global abort hotkey also require **Accessibility** permission (`ax_ok: true`, `hotkey_ok: true`).
- Isolated local server started via `control-pineapple start --run-id "$RUN_ID" --backend mock` (or `--ws-url ws://<host>:8765` against a live `vllm` GPU server).
- `control-pineapple doctor --run-id "$RUN_ID"` reports `"healthy": true` and `mac_desktop.screen_ok == true`.

- **Run safe macOS dry-run.** Execute `control-pineapple run-mac-dry --run-id "$RUN_ID" --task "Inspect live screen" -- --max-steps 3`. Exit code is `0` and stdout prints `mac_dry_check.json`.
- **Verify dry-run skipped input injection.** Inspect `artifacts/verify-$RUN_ID/mac_dry_check.json`. `mouse_unchanged` is `true`, `steps_logged` is between `1` and `3` (`3` unless green screen pixels trigger `MockTargetBackend`'s `#10b981` terminate check), and `any_executed` is `false`.
- **Verify trace bundle, annotated frames, and `ENV_STATE` / `hotkey_ok`.** Inspect `artifacts/verify-$RUN_ID/doctor.json` (`mac_desktop.hotkey_ok == true` when `ax_ok == true`), `artifacts/verify-$RUN_ID/mac_run/summary.json` (`capture_p50_ms < 20`, `preemptions` and `result` keys present), `trace.jsonl`, and `frames/step_000_click.jpg`.
- **Verify live S1/S2 `initial_plan` reasoning (vllm backend only).** With `--ws-url ws://<host>:8765`, run `control-pineapple run-mac-dry --run-id "$RUN_ID" --ws-url ws://<host>:8765 --task "Open Helium" -- --max-steps 1`. Confirm `trace.jsonl` line 0 has non-empty `reasoning`, `thinking_used: true`, `escalation_reason: "initial_plan"`, and `[Active app: ...]` inside `prompt_text`. (Note: `--dry-run` does not exercise live `CGEvent` typing, clipboard paste, mid-turn preemption, or `Cmd+Shift+.` abort; those require an interactive non-dry-run test.)
- **Proof.** Retain `doctor.json`, `mac_dry_check.json`, `mac_dry.stdout.txt`, and `artifacts/verify-$RUN_ID/mac_run/` across `control-pineapple stop`.

## Gotchas

- `--dry-run` still opens `ScreenCaptureKit`, transmits live screenshots and `ENV_STATE` over WebSocket to `pineapple serve`, and writes a real `runs/<ts>_<sid>/` folder. Keep sensitive windows off screen before running `--dry-run` against a remote GPU.
- Never run live (non-`--dry-run`) `pineapple mac` concurrently with another agent or while actively typing/clicking on the Mac: the display and input devices are a shared singleton. Press **`Cmd+Shift+.`** to abort cleanly at any step.
- For open-ended macOS desktop tasks, keep default `--action-format tool`. Using `--action-format compact` with `S2` `<think>` removes Qwen's native `computer_use` tool schema and causes long out-of-distribution thinking loops.
- macOS Retina displays may use scaled logical resolutions (such as `1710x1107` on a `2880x1864` panel). Always assert coordinates against `mac_desktop.logical_w` and `logical_h` reported by `INFO`.
- After editing `src/pineapple/clients/mac_helper.swift`, `ensure_mac_helper()` recompiles `.mac_helper` automatically based on mtime; delete `.mac_helper` if testing a clean compile.
