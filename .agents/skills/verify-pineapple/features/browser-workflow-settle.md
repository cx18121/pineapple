# Browser workflow and CDP network settle

Browser workflow verifies that Pineapple completes a multi-step SaaS web workflow (`targets/workflow_app.html`: search `'Phoenix'`, wait through a real `600 ms` `/api/search` loading spinner, open the edit modal for `ORD-204`, choose `Approved`, save through a `200 ms` `/api/save` fetch, and terminate) with zero wasted spinner turns.

## Sub-features

- `wf-cdp-settle` holds frame capture on same-origin `Document`/`XHR`/`Fetch` requests and main-frame loads (`_origin_host` + `_main_frame_id`), with a `1.5 s` timeout that prunes stale requests and (when `waited` is `True`) a `1.0 s`-guarded double `requestAnimationFrame` paint barrier before reading the `Page.startScreencast` PNG ring buffer.
- `wf-compound-action` executes click, text input (`type_at` or `left_click` + `type` with optional `submit=True` Enter), up to 4 chained `extra_actions`, `MSG_ENV_STATE`, mid-turn `MSG_INTERRUPT` preemption, modal selection, and save cleanly over binary WebSocket.
- `wf-completion` updates `window.__WORKFLOW_STATE__` to `done: true`, `saved_order: "ORD-204"`, `saved_status: "Approved"`.
- `wf-turnbased-compare` runs `pineapple browser --mode turnbased` directly against vLLM for wall-clock and spinner-turn comparison.

## How to get to it (user POV)

- Run `uv run pineapple browser --mode stream --task workflow --server-url ws://<host>:<port> --action-format compact --max-steps 20`.
- Run `uv run pineapple browser --mode stream --task workflow --server-url ws://<host>:<port> --action-format tool --max-steps 20`.
- Run `uv run pineapple browser --mode turnbased --task workflow --vllm-url http://<host>:8000 --model <model> --turnbased-pause-ms 250 --max-steps 20`.

## Driving it with control-pineapple

Preconditions:

- Live GPU `vllm` or `vllm-inproc` server running `nvidia/Qwen3.8-27B-NVFP4` (`--spec-mode dflash2` default `incoai/Qwen3.8-27B-DFlash2` `k=7`, or `MTP=5`).
- Isolated Pineapple server started via `control-pineapple start --run-id "$RUN_ID" --backend vllm --vllm-url http://127.0.0.1:8000 --model nvidia/Qwen3.8-27B-NVFP4` (or `--backend vllm-inproc -- --spec-mode dflash2` on a GPU host), or a live remote server passed via `--ws-url ws://<host>:8765`.
- `control-pineapple doctor --run-id "$RUN_ID"` reports `"healthy": true`.

- **Run streaming workflow (`tool` or `compact` mode).** Execute `control-pineapple run-browser --run-id "$RUN_ID" --task workflow -- --action-format tool --max-steps 20` (with `--ws-url` in remote mode). Exit code is `0`.
- **Verify completion and zero spinner turns.** Inspect `artifacts/verify-$RUN_ID/browser_workflow.json`. `dom_metrics.done` is `true`, `dom_metrics.searched` is `true`, `dom_metrics.saved_order` equals `"ORD-204"`, `dom_metrics.saved_status` equals `"Approved"`, and `spinner_turns` equals `0`.
- **Verify CDP settle locally when no GPU is available (mechanism check only).** Run `control-pineapple run-tests --run-id "$RUN_ID"` (exercises `test_browser_e2e_preemption_and_workflow_settle` against `start_target_http_server()` + `CDPBrowser.wait_cdp_settled(timeout_s=2.0)`). Report full LLM workflow completion as skipped/unmet precondition without a live GPU server.
- **Optional baseline comparison.** Run `uv run pineapple browser --mode turnbased --task workflow --vllm-url http://<host>:8000 --model nvidia/Qwen3.8-27B-NVFP4 --max-steps 20 --turnbased-pause-ms 250 --out "artifacts/verify-$RUN_ID/browser_workflow_turnbased.json"`. Compare `wall_s` and `spinner_turns` against `browser_workflow.json`.
- **Proof.** Retain `doctor.json`, `browser_workflow.json`, stdout/stderr logs, and optional `browser_workflow_turnbased.json` across `control-pineapple stop`.

## Gotchas

- `MockTargetBackend` cannot complete `workflow_app.html` because `workflow_app.html` has no `#ef4444` target button. Running `workflow` against `--backend mock` emits `wait` until `max_steps` and fails `dom_metrics.done == true` — report that as an unmet `vllm` precondition rather than weakening the check.
- `pineapple browser` defaults to `--action-format compact` in both `stream` and `turnbased` modes. Pass `--action-format tool` explicitly if verifying `qwen3_coder` XML tool-call parsing.
- `workflow_app.html` has `800 ms` of intentional server sleep (`600 ms` `/api/search` + `200 ms` `/api/save`); subtract `0.8 s` when evaluating pure agent overhead.
