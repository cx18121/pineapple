---
name: verify-pineapple
description: End-to-end verification harness for Pineapple's binary tile-delta WebSocket streaming server, headless Chromium CDP browser client (local benchmarks and live external URLs such as Human Benchmark Aim Trainer), live macOS ScreenCaptureKit desktop client, and trajectory/server profiling CLIs. Reach for this skill after changing src/pineapple/, benchmarks/, tests/, or targets/.
---

# Verify Pineapple

Pineapple is a Computer-Use Agent (CUA) streaming inference server and client suite with seven user-facing verification surfaces:

1. **Local browser moving-target benchmark.** Stateful binary tile-delta WebSocket server (`pineapple serve`) with `mock` (`$0` local), `vllm` (HTTP GPU), or `vllm-inproc` (embedded vLLM V1 `AsyncLLM`) backends, driven by `pineapple browser --task moving_target` over CDP `Page.startScreencast`.
2. **Local browser workflow and CDP settle.** `pineapple browser --task workflow` against `targets/workflow_app.html` (`600 ms` `/api/search` + `200 ms` `/api/save` spinners) with same-origin main-frame CDP settling and `1.0 s`-guarded double-rAF paint wait.
3. **Local browser reliability suite.** `pineapple browser --task <multi_tab|scroll_hover|drag_slider|error_recovery>` testing multi-tab `ctrl+tab`, pre-filled `replace`, `MSG_ENV_STATE` (including `<select>` options), `hover`, `drag`, `target="_blank"` auto-attach, `goto`/`go_back`, `terminate(result)`, mid-turn preemption, and async HTTP `422` + Unicode recovery.
4. **Unattended external URL and Aim Trainer streaming.** `pineapple browser --task url --url <url> --instruction <prompt>` (wrapped by `control-pineapple run-aim` for `https://humanbenchmark.com/tests/aim`) driving real live websites headlessly without touching the host mouse or keyboard.
5. **macOS desktop surface.** `pineapple mac` plus native Swift `ScreenCaptureKit`/`CGEvent` helper (`.mac_helper`, compiled from `src/pineapple/clients/mac_helper.swift`), supporting safe `--dry-run`, `ENV_STATE`, `open_app`, atomic clipboard paste, `60 ms` mid-turn preemption, and global `Cmd+Shift+.` abort.
6. **In-process vLLM V1 engine and deterministic `pytest` suite.** `pineapple serve --backend vllm-inproc` (`src/pineapple/engine.py`: zero-copy RGB ingestion, `DFlash2`/`MTP`, `48K` context rollover, lock-free concurrency, `AsyncLLM.abort`) and `uv run pytest` (`tests/`).
7. **Offline trace analyzer and server profiler CLIs.** `benchmarks/capture.py` (`32x32` dirty-tile ratios) and `benchmarks/bench.py` (multi-turn SSE concurrency sweeps, SGLang kernel traces, CPU multimodal preprocessing).

Read [`features/README.md`](./features/README.md) first to pick the feature recipes covering your change.

## Launch

Every verification run uses a unique `RUN_ID` (`RUN_ID="run-$(date +%s)-$$"`), an ephemeral localhost port, disposable scratch state at `/tmp/pineapple-verify-$RUN_ID/`, and a surviving evidence directory at `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/`.

Start an isolated local `mock` server (runs `uv sync --quiet`, launches `.venv/bin/python -m pineapple.server` directly so the PID matches the TCP socket owner, waits for `PINEAPPLE_SERVER_READY`, and verifies a real binary `MSG_OPEN -> MSG_READY` handshake):

```bash
HELPER="/Users/charliexue/Projects/personal/pineapple/.agents/skills/verify-pineapple/scripts/control-pineapple"
RUN_ID="run-$(date +%s)-$$"
"$HELPER" start --run-id "$RUN_ID" --backend mock
```

Start an isolated local server pointing at a live OpenAI-compatible vLLM GPU endpoint (or pass `--backend vllm-inproc -- --spec-mode dflash2` on a GPU host):

```bash
"$HELPER" start --run-id "$RUN_ID" --backend vllm --vllm-url "http://127.0.0.1:8000" --model "nvidia/Qwen3.8-27B-NVFP4"
```

Or target an already-running remote Pineapple GPU server (`ws://<host>:8765`) without starting a local server by passing `--ws-url "$REMOTE_WS"` to `doctor`, `run-browser`, `run-aim`, or `run-mac-dry` (never call `stop` for a remote server you did not start).

**Isolation rules.**
- Multiple `pineapple serve` + `pineapple browser` runs (including `run-aim` and `--task url`) isolate cleanly side by side: each binds its own ephemeral WebSocket port, ephemeral target HTTP server port, ephemeral Chromium CDP port, and unique `mkdtemp` Chrome profile without touching the host display or input devices.
- **Never run two live (non-`--dry-run`) `pineapple mac` sessions concurrently**, and never run live `pineapple mac` unattended while a user is operating the Mac: both share the single physical display, cursor, and keyboard.

## Doctor

Run the read-only health check before driving any feature, and again after any failed drive:

```bash
"$HELPER" doctor --run-id "$RUN_ID"
```

Against a remote GPU server:

```bash
"$HELPER" doctor --run-id "$RUN_ID" --ws-url "ws://<host>:8765"
```

Doctor writes `artifacts/verify-$RUN_ID/doctor.json` and checks:
1. Local mode only: the exact PID started by `RUN_ID` is alive and `lsof` confirms that exact PID owns the listening TCP port.
2. A live binary `MSG_OPEN -> MSG_READY` WebSocket handshake succeeds and returns a `session_id`.
3. A local Chromium or `chrome-headless-shell` binary is discoverable by `pineapple.clients.browser.find_chromium_binary()`.
4. On macOS, `.mac_helper` compiles cleanly and `INFO` reports `screen_ok`, `ax_ok`, `hotkey_ok`, and non-zero `cap_w`/`cap_h`/`logical_w`/`logical_h`.

Refuse to drive an instance if `doctor` exits non-zero or reports `healthy: false`.

## Drive

Use the feature map in [`features/README.md`](./features/README.md) as the source of truth for commands and assertions:

- **Browser moving-target stream (`moving_target.html`):**
  ```bash
  "$HELPER" run-browser --run-id "$RUN_ID" --task moving_target -- --rounds 25 --max-steps 35 --idle-check-s 2.0
  ```
- **Browser workflow and CDP network settle (`workflow_app.html`, requires `vllm` backend for full LLM completion):**
  ```bash
  "$HELPER" run-browser --run-id "$RUN_ID" --task workflow -- --action-format compact --max-steps 20
  ```
- **Browser reliability suite (`multi_tab`, `scroll_hover`, `drag_slider`, `error_recovery`, requires `vllm` backend for full VLM completion):**
  ```bash
  "$HELPER" run-browser --run-id "$RUN_ID" --ws-url "ws://<host>:8765" --task multi_tab -- --action-format tool --max-steps 25
  ```
- **Unattended live Aim Trainer (`https://humanbenchmark.com/tests/aim`, requires `vllm` backend, zero desktop interference):**
  ```bash
  "$HELPER" run-aim --run-id "$RUN_ID" --ws-url "ws://<host>:8765"
  ```
  Override default `tool` S1/S2 mode for stateless `compact` speed checks via trailing args after `--`:
  ```bash
  "$HELPER" run-aim --run-id "$RUN_ID" --ws-url "ws://<host>:8765" -- --action-format compact --stateless --max-steps 40 --instruction "Click the white and blue target circle on the Aim Trainer immediately. If the final Average time per target score screen is shown with Save score and Try again buttons, output done()."
  ```
- **Deterministic `$0` unit & integration test suite (`tests/`):**
  ```bash
  "$HELPER" run-tests --run-id "$RUN_ID"
  ```
- **macOS desktop safe dry-run (`pineapple mac --dry-run`):**
  ```bash
  "$HELPER" run-mac-dry --run-id "$RUN_ID" --task "Verify desktop capture" -- --max-steps 3
  ```
- **Offline trace analyzer (`benchmarks/capture.py`) and server profiler (`benchmarks/bench.py`):** invoke directly via `uv run python benchmarks/capture.py ...` and `uv run python benchmarks/bench.py ...` from `/Users/charliexue/Projects/personal/pineapple` as documented in [`features/trace-and-profile.md`](./features/trace-and-profile.md).

## Evidence

Proof artifacts live in `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/` and survive `stop`.

**Proof standards.**
- Drive the real user path (real Chromium CDP and real binary WebSocket packets, or real `ScreenCaptureKit` frames), never unit-level stubs or internal state setters for end-to-end journeys.
- Capture both the action and the resulting state: DOM metrics (`window.__PINEAPPLE_METRICS__`, `window.__WORKFLOW_STATE__`, or `dom_metrics.page_text` + `--screenshot-out`), per-step `trace.jsonl`, `preemptions`/`result` keys, and annotated crosshair frames (`step_NNN_click.jpg`) for macOS runs.
- Verify side effects alongside stdout: check JSON output files on disk, `s1_steps`, `s2_steps`, `bytes_sent_kb`, `tile_delta_packets`, `idle_bytes_sent == 0`, and `spinner_turns == 0`.
- **What `pineapple mac --dry-run` actually skips vs executes.** `--dry-run` **still** starts `ScreenCaptureKit`, opens a real WebSocket session to `pineapple serve`, transmits live screen frames and `MSG_ENV_STATE` over the network, and writes `runs/<ts>_<sid>/` to disk. It skips **only** `desktop.execute_action()`, animation settle polling, mid-turn preemption, and `Cmd+Shift+.` abort checks. `control-pineapple run-mac-dry` observes `MOUSE_POS` before and after and checks `any_executed == false` in `trace.jsonl`.
- **Stand-in disclosure.** Running with `--backend mock` proves the binary wire protocol, tile-delta canvas reconstruction, Chromium CDP `Page.startScreencast` capture/click injection, idle gating, and macOS `ScreenCaptureKit` pipeline. It does **not** prove live VLM grounding, `DFlash2`/`MTP` decode speed, XGrammar compliance, S1/S2 escalation, `workflow_app.html` completion, or `humanbenchmark.com/tests/aim` scores — disclose those as unverified unless also run against a live `vllm` or `vllm-inproc` GPU endpoint.

## Cleanup

Always tear down any local server you started (including after failed runs) so no process or port is stranded:

```bash
"$HELPER" stop --run-id "$RUN_ID"
```

`stop` copies the final server log into `artifacts/verify-$RUN_ID/server_final.log`, terminates **only** the exact PID stored in `/tmp/pineapple-verify-$RUN_ID/state.json` (never `pkill` by process name), removes `/tmp/pineapple-verify-$RUN_ID/`, and preserves `artifacts/verify-$RUN_ID/`. Confirm `ls -la /Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/` after `stop` to verify evidence survived cleanup.

## Helpers

- [`scripts/control-pineapple`](./scripts/control-pineapple) — executable lifecycle and driving wrapper supporting `start`, `doctor`, `run-tests`, `run-browser`, `run-aim`, `run-mac-dry`, and `stop` scoped by `--run-id` (plus `--ws-url` for remote GPU servers).
