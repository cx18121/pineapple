# Browser external URL and Aim Trainer

Browser external URL streaming drives real public websites (such as `https://humanbenchmark.com/tests/aim`) inside an isolated headless `1280x720` Chromium browser over binary tile-delta WebSocket, verifying real-world VLM grounding, S1/S2 revisit/entropy gating, and third-party ad/iframe settle immunity without touching the host mouse or keyboard.

## Sub-features

- `url-aim-tool-s1s2` completes all 30 targets on `https://humanbenchmark.com/tests/aim` in stateful native `tool` mode (constant Qwen3.8 S1/S2 prefix + `reasoning_effort="low"`), proving `VisualStateTracker` (`revisits >= 2`), `repeat_streak >= 2`, and consecutive-digit-filtered entropy avoid false `S2` escalations (`s2_steps == 0` when clicks hit).
- `url-aim-compact-speed` completes all 30 targets in `--stateless` `compact` XGrammar mode (skipping `logprobs`, preemption, and `MSG_ENV_STATE`) over CDP `Page.startScreencast` PNG ring buffer (`3–15 ms` capture).
- `url-same-origin-settle` ignores third-party ad/analytics iframes and XHR beacons via `_origin_host` + `_main_frame_id` filtering (`0.45 s` settle budget for `--task url`), stale-request pruning, and `1.0 s`-guarded double-rAF paint settle.
- `url-final-proof` captures `dom_metrics.page_text` (containing the final `Average time per target` score), `preemptions`, `result` (from `terminate(result)`), `--trace-out` JSONL, and `--screenshot-out` JPEG evidence.

## How to get to it (user POV)

- Run `uv run pineapple browser --mode stream --task url --url "<https://...>" --instruction "<goal>" --server-url ws://<host>:<port> --action-format tool --max-steps 45 --screenshot-out <path>`.
- Or invoke `control-pineapple run-aim --run-id "$RUN_ID" --ws-url ws://<host>:8765` for the standardized Human Benchmark Aim Trainer verification.

## Driving it with control-pineapple

Preconditions:

- Live GPU `vllm` or `vllm-inproc` Pineapple server reachable via `--ws-url ws://<host>:8765` (or started locally via `control-pineapple start --backend vllm ...`).
- Outbound HTTPS access to `https://humanbenchmark.com/tests/aim`.
- `control-pineapple doctor --run-id "$RUN_ID" --ws-url ws://<host>:8765` reports `"healthy": true` and a valid `chromium_binary`.

- **Run stateful native `tool` S1/S2 Aim Trainer test.** Execute `control-pineapple run-aim --run-id "$RUN_ID" --ws-url ws://<host>:8765`. Exit code is `0` and stdout prints `aim_trainer.json`.
- **Verify 30-target completion and zero false S2 escalations.** Inspect `artifacts/verify-$RUN_ID/aim_trainer.json` and `aim_trainer_final.jpg`. `dom_metrics.page_text` contains `"Average time per target"` and `"ms"`, `steps` is between `31` and `36` (`32` for `30/30` zero-miss completion), `s2_steps` is at most `2` (`0` on a clean run), `full_frame_packets` equals `1`, and `capture_p50_ms` is under `25`.
- **Verify stateless `compact` speed mode.** Execute `control-pineapple run-browser --run-id "$RUN_ID" --ws-url ws://<host>:8765 --task url -- --url "https://humanbenchmark.com/tests/aim" --instruction "Click the white and blue target circle on the Aim Trainer immediately. If the final Average time per target score screen is shown with Save score and Try again buttons, output done()." --action-format compact --stateless --max-steps 40`. Inspect `artifacts/verify-$RUN_ID/browser_url.json` and `browser_url_final.jpg`: `dom_metrics.page_text` contains `"Average time per target"`, `s2_steps` equals `0`, `preemptions` equals `0`, and `capture_p50_ms` is under `25`.
- **Proof.** Retain `doctor.json`, `aim_trainer.json`, `aim_trainer_final.jpg`, `browser_url.json`, and `browser_url_final.jpg`.

## Gotchas

- `MockTargetBackend` cannot drive `https://humanbenchmark.com/tests/aim` (there is no `#ef4444` red button). Report `--task url` / `run-aim` as `verified-unreachable` due to unmet live `vllm` GPU precondition when only `mock` is available.
- Never use `--action-format compact` with stateful `S2` `<think>` on open-ended multi-app workflows: omitting Qwen's native `computer_use` tool schema degrades `<think>` planning. Use `--action-format tool` for stateful S1/S2 and `--action-format compact --stateless` for fast S1 target clicking.
- Public website availability or ad-layout changes on `humanbenchmark.com` can shift non-target pixels; if `aim_trainer_final.jpg` shows an interstitial or consent banner instead of the score, report the external page state rather than weakening assertions.
