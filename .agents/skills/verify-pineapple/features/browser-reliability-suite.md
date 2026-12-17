# Browser reliability suite (multi-tab, scroll-hover, drag-slider, error recovery)

Browser reliability suite exercises the four real-world web interaction patterns that most often break CUA runtimes: multi-tab state transfer with pre-filled input replacement (`multi_tab`), long-page scrolling with hover-only menus (`scroll_hover`), pointer drag-and-drop Kanban cards and range sliders (`drag_slider`), and delayed async validation error recovery with Unicode input (`error_recovery`).

## Sub-features

- `rel-multi-tab` opens two tabs (`multi_tab_source.html` and `multi_tab_form.html`), sends `[URL | Tabs | Focus]` via `MSG_ENV_STATE`, switches tabs via `key(ctrl+tab)`, replaces pre-filled inputs (`replace=True`), and verifies `INV-8842-ZETA` and `4750`.
- `rel-scroll-hover` sends `Scroll: X%` via `MSG_ENV_STATE`, scrolls `long_scroll_hover.html` (scaling small wheel-notch deltas `0 < |dy| <= 20` by `40x`) to `prod-eu-west-34`, uses `hover` to reveal `.restart-btn`, clicks it, and displays the fixed `#banner` toast.
- `rel-drag-slider` executes interpolated CDP `drag` actions on `drag_slider.html` to move `Deploy v2.4` into `Done` and drag the Canary Traffic slider thumb to `75%` (`68..82`).
- `rel-error-recovery` settles through the `350 ms` `/api/submit_ticket` spinner (`0` spinner turns), reads the HTTP `422` error banner, updates code to `SUP-401-URGENT` and note to include Unicode `café ✓`, resubmits, and confirms the modal.
- `rel-browser-controls` handles headless `<select>` controls (exposing `[current: ... | options: ...]` in `MSG_ENV_STATE`, React-safe arrow/type-ahead/text selection), `target="_blank"` popup tab auto-attach, `goto`/`go_back`, `terminate(result)`, mid-turn `MSG_INTERRUPT` preemption (`preemptions` key), and `48K`-token context rollover.

## How to get to it (user POV)

- Run any task via `uv run pineapple browser --mode stream --task <multi_tab|scroll_hover|drag_slider|error_recovery> --server-url ws://<host>:<port> --action-format tool --trace-out <trace.jsonl> --screenshot-out <final.jpg>`.
- Or invoke `control-pineapple run-browser --run-id "$RUN_ID" --ws-url ws://<host>:8765 --task <task> -- --action-format tool --max-steps 25`.

## Driving it with control-pineapple

Preconditions:

- Live GPU `vllm` or `vllm-inproc` Pineapple server reachable via `--ws-url ws://<host>:8765` (default `nvidia/Qwen3.8-27B-NVFP4` with `DFlash2` or `MTP=5`), or `control-pineapple run-tests` when verifying CDP/DOM mechanics offline.
- `control-pineapple doctor --run-id "$RUN_ID" --ws-url ws://<host>:8765` reports `"healthy": true` and a valid `chromium_binary`.

- **Run all four reliability tasks in native `tool` mode.** Execute `control-pineapple run-browser --run-id "$RUN_ID" --ws-url ws://<host>:8765 --task "$T" -- --action-format tool --max-steps 30` for `T` in `multi_tab`, `scroll_hover`, `drag_slider`, `error_recovery`. Every command exits `0`.
- **Verify deterministic DOM completion.** Inspect `artifacts/verify-$RUN_ID/browser_<task>.json` for all four tasks:
  - `multi_tab`: `dom_metrics.done == true`, `submitted_ref == "INV-8842-ZETA"`, `submitted_amount == "4750"`.
  - `scroll_hover`: `dom_metrics.done == true`, `hovered_target == true`, `restarted_node == "prod-eu-west-34"`.
  - `drag_slider`: `dom_metrics.done == true`, `card_in_done == true`, `68 <= slider_value <= 82`.
  - `error_recovery`: `dom_metrics.done == true`, `saw_error == true`, `spinner_turns == 0`, `submitted_code == "SUP-401-URGENT"`, `"café ✓" in submitted_note`.
- **Inspect step-by-step traces and final screenshots.** Confirm `artifacts/verify-$RUN_ID/browser_<task>.trace.jsonl` has one JSON record per step (including `env_state`, `action`, `action_entropy`, `escalation_reason`, `model_used`) and `browser_<task>_final.jpg` renders the green completion banner.
- **Proof.** Retain `doctor.json`, all four `browser_<task>.json`, `browser_<task>.trace.jsonl`, and `browser_<task>_final.jpg` files.

## Gotchas

- `MockTargetBackend` cannot solve these four tasks (none have a `#ef4444` red target button). When no live `vllm` GPU is available, test DOM/CDP mechanics directly via scripted `CDPBrowser` actions and report full VLM completion as `verified-unreachable` due to unmet live `vllm` precondition.
- In `error_recovery`, the red validation banner shifts `#submit-btn` downward on screen; any scripted test must re-query bounding boxes after the banner renders.
- Use `--action-format compact` for standard stateful runs or `--action-format tool` explicitly when verifying native XML `computer_use` parsing.
