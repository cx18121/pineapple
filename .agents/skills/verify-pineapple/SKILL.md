---
name: verify-pineapple
description: End-to-end verification harness for Pineapple's binary tile-delta WebSocket streaming server, headless Chromium CDP browser client, live macOS ScreenCaptureKit desktop client, and trajectory/server profiling CLIs. Reach for this skill after changing protocol.py, backend.py, server.py, client.py, mac_client.py, mac_helper.swift, capture.py, bench.py, or targets/.
---

# Verify Pineapple

Pineapple is a Computer-Use Agent (CUA) streaming inference server and client suite with four user-facing surfaces:

1. **Primary surface.** Stateful binary tile-delta WebSocket server (`server.py`) with `mock` (local `$0` verification) and `vllm` (live GPU VLM) backends, driven by `client.py` (headless Chromium via raw CDP).
2. **macOS desktop surface.** `mac_client.py` plus native Swift `ScreenCaptureKit`/`CGEvent` helper (`.mac_helper`, compiled from `mac_helper.swift`), supporting safe `--dry-run` and live desktop control.
3. **Trajectory analysis CLI.** `capture.py` for pulling and analyzing `32x32` dirty-tile ratios across desktop traces.
4. **Server profiling CLI.** `bench.py` for multi-turn SSE concurrency sweeps, SGLang kernel traces, and isolated CPU multimodal preprocessing benchmarks.

Read [`features/README.md`](./features/README.md) first to pick the feature recipes covering your change.

## Launch

Every verification run uses a unique `RUN_ID` (`RUN_ID="$(date +%s)-$$"`), an ephemeral localhost port, disposable scratch state at `/tmp/pineapple-verify-$RUN_ID/`, and a surviving evidence directory at `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/`.

Start an isolated local `mock` server (runs `uv sync --quiet`, waits for `PINEAPPLE_SERVER_READY`, and verifies a real binary `MSG_OPEN -> MSG_READY` handshake):

```bash
HELPER="/Users/charliexue/Projects/personal/pineapple/.agents/skills/verify-pineapple/scripts/control-pineapple"
RUN_ID="run-$(date +%s)-$$"
"$HELPER" start --run-id "$RUN_ID" --backend mock
```

Start an isolated server pointing at a live OpenAI-compatible vLLM GPU endpoint (required for full LLM reasoning and `workflow_app.html` completion):

```bash
"$HELPER" start --run-id "$RUN_ID" --backend vllm --vllm-url "http://127.0.0.1:8000" --model "Qwen/Qwen3.5-35B-A3B-FP8"
```

**Isolation rules.**
- Multiple `server.py` + `client.py` browser runs isolate cleanly side by side (each binds its own ephemeral WebSocket port, ephemeral target HTTP server port, ephemeral Chromium CDP port, and unique `mkdtemp` Chrome profile).
- **Never run two live (non-`--dry-run`) `mac_client.py` sessions concurrently**, and never run live `mac_client.py` unattended while a user is operating the Mac: both share the single physical display, cursor, and keyboard.

## Doctor

Run the read-only health check before driving any feature, and again whenever a run behaves unexpectedly:

```bash
"$HELPER" doctor --run-id "$RUN_ID"
```

Doctor verifies all five conditions and writes `artifacts/verify-$RUN_ID/doctor.json`:
1. The exact PID started by this `RUN_ID` is alive.
2. `lsof` confirms that exact PID owns the listening TCP port.
3. A real binary `MSG_OPEN -> MSG_READY` WebSocket handshake succeeds and returns a `session_id`.
4. A local Chromium or `chrome-headless-shell` binary is discoverable by `client.find_chromium_binary()`.
5. On macOS, `.mac_helper` compiles cleanly and `INFO` reports `screen_ok`, `ax_ok`, and non-zero `cap_w`/`cap_h`/`logical_w`/`logical_h`.

Refuse to drive an instance if `doctor` exits non-zero or reports `healthy: false`.

## Drive

Use the feature map in [`features/README.md`](./features/README.md) as the source of truth for commands and assertions:

- **Browser moving-target stream (`moving_target.html`):**
  ```bash
  "$HELPER" run-browser --run-id "$RUN_ID" --task moving_target -- --rounds 25 --max-steps 35 --idle-check-s 2.0
  ```
- **Browser workflow + CDP network settle (`workflow_app.html`, requires `--backend vllm` for full LLM completion):**
  ```bash
  "$HELPER" run-browser --run-id "$RUN_ID" --task workflow -- --max-steps 20 --action-format compact
  ```
- **macOS desktop safe dry-run (`mac_client.py --dry-run`):**
  ```bash
  "$HELPER" run-mac-dry --run-id "$RUN_ID" --task "Verify desktop capture" -- --max-steps 3
  ```
- **Offline trace analyzer (`capture.py`) and server profiler (`bench.py`):** invoke directly via `uv run python capture.py ...` and `uv run python bench.py ...` from `/Users/charliexue/Projects/personal/pineapple` as documented in [`features/trace-and-profile.md`](./features/trace-and-profile.md).

## Evidence

Proof artifacts live in `/Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/` and survive `stop`.

**Proof standards.**
- Drive the real user path (real Chromium CDP and real binary WebSocket packets, or real `ScreenCaptureKit` frames), never unit-level stubs or internal state setters.
- Capture both the action and the resulting state: DOM metrics (`window.__PINEAPPLE_METRICS__` or `window.__WORKFLOW_STATE__`), per-step `trace.jsonl` (with `reasoning`, `raw_output`, `action`, `action_entropy`, `revisit_count`), and annotated crosshair frames (`step_NNN_click.jpg`) for macOS runs.
- Verify side effects alongside stdout: check JSON output files on disk, `bytes_sent_kb`, `tile_delta_packets`, `idle_bytes_sent == 0`, and `spinner_turns == 0`.
- **What `mac_client.py --dry-run` actually skips vs executes.** Do not trust the flag name blindly: `--dry-run` **still** starts `ScreenCaptureKit`, opens a real WebSocket session to `server.py`, transmits live screen frames over the network, and writes `runs/<ts>_<sid>/` to disk. It skips **only** `desktop.execute_action()` (mouse/keyboard injection). `control-pineapple run-mac-dry` observes `MOUSE_POS` before and after and checks `any_executed == false` in `trace.jsonl` to prove no input was injected.
- **Stand-in disclosure.** Running with `--backend mock` proves the binary wire protocol, tile-delta canvas reconstruction, Chromium CDP capture/click injection, idle gating, and macOS `ScreenCaptureKit` pipeline. It does **not** prove live VLM grounding, `MTP=3` decode speed, XGrammar regex compliance, or `workflow_app.html` LLM task completion — disclose those as unverified unless also run with `--backend vllm` on a live GPU.

## Cleanup

Always tear down after every run (including failed runs) so no server process or port is stranded:

```bash
"$HELPER" stop --run-id "$RUN_ID"
```

`stop` copies the final server log into `artifacts/verify-$RUN_ID/server_final.log`, terminates **only** the exact PID stored in `/tmp/pineapple-verify-$RUN_ID/state.json` (never `pkill` by process name), deletes `/tmp/pineapple-verify-$RUN_ID/`, and leaves `artifacts/verify-$RUN_ID/` intact. Confirm `ls -la /Users/charliexue/Projects/personal/pineapple/artifacts/verify-$RUN_ID/` after `stop` to prove evidence survived cleanup.

## Helpers

- [`scripts/control-pineapple`](./scripts/control-pineapple) — executable lifecycle and driving wrapper supporting `start`, `doctor`, `run-browser`, `run-mac-dry`, and `stop` scoped strictly by `--run-id`.
