# Browser external URL and Aim Trainer

Browser external URL streaming drives real public websites (such as `https://humanbenchmark.com/tests/aim`) inside an isolated headless `1280x720` Chromium browser over binary tile-delta WebSocket, verifying real-world VLM grounding, S1/S2 revisit/entropy gating, and third-party ad/iframe settle immunity without touching the host mouse or keyboard.

## Sub-features

- `url-aim-tool-s1s2` completes all 30 targets on `https://humanbenchmark.com/tests/aim` in stateful native `tool` mode, proving `VisualStateTracker` (`32x32` tile-luma grid) and non-digit entropy filtering avoid false `S2` escalations (`s2_steps == 0` when clicks hit).
- `url-aim-compact-speed` completes all 30 targets in stateless `compact` XGrammar mode for peak live-website click speed (`Average time per target` typically under `350 ms` including Chromium's `~70 ms` PNG readback).
- `url-same-origin-settle` ignores third-party ad/analytics iframes and XHR beacons via `_origin_host` + `_main_frame_id` filtering and stale-request pruning so background ad requests never add `1 s` stalls per click.
- `url-final-proof` captures both `dom_metrics.page_text` (containing the final `Average time per target` score) and `--screenshot-out` JPEG evidence.

## How to get to it (user POV)

- Run `uv run python client.py --mode stream --task url --url "<https://...>" --instruction "<goal>" --server-url ws://<host>:<port> --action-format tool --max-steps 45 --screenshot-out <path>`.
- Or invoke `control-pineapple run-aim --run-id "$RUN_ID" --ws-url ws://<host>:8765` for the standardized Human Benchmark Aim Trainer verification.

## Driving it with control-pineapple

Preconditions:

- Live GPU `vllm` Pineapple server reachable via `--ws-url ws://<host>:8765` (or started locally via `control-pineapple start --backend vllm ...`).
- Outbound HTTPS access to `https://humanbenchmark.com/tests/aim`.
- `control-pineapple doctor --run-id "$RUN_ID" --ws-url ws://<host>:8765` reports `"healthy": true` and a valid `chromium_binary`.

- **Run stateful native `tool` S1/S2 Aim Trainer test.** Execute `control-pineapple run-aim --run-id "$RUN_ID" --ws-url ws://<host>:8765`. Exit code is `0` and stdout prints `aim_trainer.json`.
- **Verify 30-target completion and zero false S2 escalations.** Inspect `artifacts/verify-$RUN_ID/aim_trainer.json` and `aim_trainer_final.jpg`. `dom_metrics.page_text` contains `"Average time per target"` and `"ms"`, `steps` is between `31` and `36` (`32` for `30/30` zero-miss completion), `s2_steps` is at most `2` (`0` on a clean run), `full_frame_packets` equals `1`, and `wire_plus_server_p50_ms` is under `450`.
- **Verify stateless `compact` speed mode.** Execute `control-pineapple run-browser --run-id "$RUN_ID" --ws-url ws://<host>:8765 --task url -- --url "https://humanbenchmark.com/tests/aim" --instruction "Click the white and blue target circle on the Aim Trainer immediately. If the final Average time per target score screen is shown with Save score and Try again buttons, output done()." --action-format compact --stateless --max-steps 40 --screenshot-out "artifacts/verify-$RUN_ID/aim_compact_final.jpg"`. Inspect `artifacts/verify-$RUN_ID/browser_url.json`: `dom_metrics.page_text` contains `"Average time per target"`, `s2_steps` equals `0`, `decode_p50_ms` is under `60`, and `e2e_step_p50_ms` is under `380` (confirming third-party ad requests did not wedge `wait_cdp_settled`).
- **Proof.** Retain `doctor.json`, `aim_trainer.json`, `aim_trainer_final.jpg`, `browser_url.json`, and `aim_compact_final.jpg`.

## Gotchas

- `MockTargetBackend` cannot drive `https://humanbenchmark.com/tests/aim` (there is no `#ef4444` red button). Report `--task url` / `run-aim` as `verified-unreachable` due to unmet live `vllm` GPU precondition when only `mock` is available.
- Never use `--action-format compact` with stateful `S2` `<think>` on open-ended multi-app workflows: omitting Qwen3.5's native `computer_use` tool schema degrades `<think>` planning. Use `--action-format tool` for stateful S1/S2 and `--action-format compact --stateless` for fast S1 target clicking.
- Public website availability or ad-layout changes on `humanbenchmark.com` can shift non-target pixels; if `aim_trainer_final.jpg` shows an interstitial or consent banner instead of the score, report the external page state rather than weakening assertions.
