# Browser moving-target stream

Browser moving-target stream drives a real `1280x720` Chromium viewport over raw CDP and Pineapple's binary tile-delta WebSocket to click a jumping `#ef4444` target button, measuring true in-DOM `paint -> mousedown` reaction time, hit rate, wire efficiency, and motionless idle silence.

## Sub-features

- `mt-handshake` opens a binary WebSocket session (`MSG_OPEN -> MSG_READY`) with an ephemeral session ID.
- `mt-tile-delta` sends one initial `FULL_FRAME` followed by compact lossless `32x32` `TILE_DELTA` packets for localized button jumps.
- `mt-accuracy-speed` clicks every spawned target with zero misses and records in-DOM `reaction_p50_ms`, `clicks_per_min`, `s1_steps`, and `s2_steps`.
- `mt-idle-zero` observes zero dirty tiles (`idle_bytes_sent == 0`) while the completed screen stays motionless.

## How to get to it (user POV)

- Run `uv run python client.py --mode stream --task moving_target --server-url ws://<host>:<port> --rounds <N> --idle-check-s <S>` against a running `server.py`.
- Open `targets/moving_target.html?rounds=<N>` in a browser and drive it with `mac_client.py --stateless`.

## Driving it with control-pineapple

Preconditions:

- Isolated local server started via `control-pineapple start --run-id "$RUN_ID" --backend mock` (or `--ws-url ws://<host>:8765` against a live `vllm` GPU server).
- `control-pineapple doctor --run-id "$RUN_ID"` reports `"healthy": true` and a valid `chromium_binary`.

- **Run moving-target stream with idle check.** Execute `control-pineapple run-browser --run-id "$RUN_ID" --task moving_target -- --rounds 25 --max-steps 35 --idle-check-s 2.0`. Exit code is `0` and stdout prints the JSON summary.
- **Verify hits and DOM completion.** Inspect `artifacts/verify-$RUN_ID/browser_moving_target.json`. `dom_metrics.done` is `true`, `dom_metrics.hits` equals `25`, `dom_metrics.misses` equals `0`, `dom_metrics.hit_rate` equals `1`, `s1_steps` equals `25`, and `s2_steps` equals `0`.
- **Verify tile-delta efficiency.** In the same JSON report, `full_frame_packets` equals `1`, `tile_delta_packets` equals `24`, `dirty_ratio_p50` is under `0.08`, and `bytes_sent_kb` is under `300`.
- **Verify motionless idle silence.** In the same JSON report, `idle_bytes_sent` equals `0` (counting dirty tile coordinates detected during `--idle-check-s`, none of which trigger packets).
- **Verify pipeline budget.** On `mock`, `diff_pack_p50_ms` is under `10`, `exec_p50_ms` is under `5`, and `dom_metrics.reaction_p50_ms` is under `80`. On live `vllm` (`Qwen/Qwen3.5-35B-A3B-FP8` with `MTP=3` and `--action-format compact`), `decode_p50_ms` is under `55` and `dom_metrics.reaction_p50_ms` is under `240`.
- **Proof.** Retain `artifacts/verify-$RUN_ID/doctor.json`, `artifacts/verify-$RUN_ID/browser_moving_target.json`, `browser_moving_target.stdout.txt`, and `browser_moving_target.stderr.txt` across `control-pineapple stop`.

## Gotchas

- `MockTargetBackend` locates the red `#ef4444` target directly by RGB color and terminates on `#10b981`, while `client.py` exits on `window.__PINEAPPLE_METRICS__.done` right before sending the green banner frame. Passing on `mock` proves the streaming protocol, tile reconstruction, and CDP capture/click loop, not VLM coordinate grounding.
- The first round on `vllm` with `--action-format compact` after a cold server start includes one-time XGrammar regex compilation (~1.5 s); check `dom_metrics.reaction_p50_ms`, not round 0 alone.
- `client.py` defaults to `--action-format compact`. Pass `--action-format tool` explicitly if verifying `qwen3_coder` XML tool-call parsing.
