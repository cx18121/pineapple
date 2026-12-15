# Browser workflow and CDP network settle

Browser workflow verifies that Pineapple completes a multi-step SaaS web workflow (`targets/workflow_app.html`: search `'Phoenix'`, wait through a real `600 ms` `/api/search` loading spinner, open the edit modal for `ORD-204`, choose `Approved`, save through a `200 ms` `/api/save` fetch, and terminate) with zero wasted spinner turns.

## Sub-features

- `wf-cdp-settle` holds frame capture on in-flight CDP `Document`/`XHR`/`Fetch` events until `/api/search` and `/api/save` finish and paint, preventing blank loading-spinner turns.
- `wf-compound-action` executes click, text input (`type_at` or `left_click` + `type`), modal selection, and save cleanly over binary WebSocket.
- `wf-completion` updates `window.__WORKFLOW_STATE__` to `done: true`, `saved_order: "ORD-204"`, `saved_status: "Approved"`.
- `wf-turnbased-compare` runs the matched `client.py --mode turnbased` baseline against the same vLLM endpoint for wall-clock and spinner-turn comparison.

## How to get to it (user POV)

- Run `uv run python client.py --mode stream --task workflow --server-url ws://<host>:<port> --action-format compact --max-steps 20`.
- Run `uv run python client.py --mode turnbased --task workflow --vllm-url http://<host>:8000 --model <model> --turnbased-pause-ms 250 --max-steps 20`.

## Driving it with control-pineapple

Preconditions:

- Live GPU vLLM server running `Qwen/Qwen3.5-35B-A3B-FP8` (with `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --speculative-config '{"method":"mtp","num_speculative_tokens":3}'`).
- Isolated Pineapple server started via `control-pineapple start --run-id "$RUN_ID" --backend vllm --vllm-url http://127.0.0.1:8000 --model Qwen/Qwen3.5-35B-A3B-FP8`.
- `control-pineapple doctor --run-id "$RUN_ID"` reports `"healthy": true`.

- **Run streaming workflow (compact mode).** Execute `control-pineapple run-browser --run-id "$RUN_ID" --task workflow -- --action-format compact --max-steps 20`. Exit code is `0`.
- **Verify completion and zero spinner turns.** Inspect `artifacts/verify-$RUN_ID/browser_workflow.json`. `dom_metrics.done` is `true`, `dom_metrics.searched` is `true`, `dom_metrics.saved_order` equals `"ORD-204"`, `dom_metrics.saved_status` equals `"Approved"`, and `spinner_turns` equals `0`.
- **Verify CDP settle locally when no GPU is available (mechanism check only).** Run `uv run python -c` driving `CDPBrowser.execute_action` on the Search box (`180,100`), typing `"Phoenix"`, clicking Search (`440,100`), calling `wait_cdp_settled(timeout_s=2.0)`, and reading `window.__WORKFLOW_STATE__`. `waited` is `True`, `searched` is `True`, and `spinner_visible` is `False`. Report full LLM workflow completion as skipped/unmet precondition without a live vLLM server.
- **Optional baseline comparison.** Run `uv run python client.py --mode turnbased --task workflow --vllm-url http://127.0.0.1:8000 --model Qwen/Qwen3.5-35B-A3B-FP8 --max-steps 20 --turnbased-pause-ms 250 --out "artifacts/verify-$RUN_ID/browser_workflow_turnbased.json"`. Compare `wall_s` and `spinner_turns` against `browser_workflow.json`.
- **Proof.** Retain `doctor.json`, `browser_workflow.json`, stdout/stderr logs, and optional `browser_workflow_turnbased.json` across `control-pineapple stop`.

## Gotchas

- `MockTargetBackend` cannot complete `workflow_app.html` because `workflow_app.html` has no `#ef4444` target button. Running `workflow` against `--backend mock` will emit `wait` until `max_steps` and fail `dom_metrics.done == true` — report that as an unmet `--backend vllm` precondition rather than weakening the check.
- `workflow_app.html` has `800 ms` of intentional server sleep (`600 ms` `/api/search` + `200 ms` `/api/save`); subtract `0.8 s` when evaluating pure agent overhead.
- If testing `--action-format tool`, ensure vLLM was launched with `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.
