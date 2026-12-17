# Pineapple

Pineapple is an open-weight streaming runtime for live browser and macOS computer use. It pairs a binary tile-delta WebSocket server with an embedded vLLM V1 engine and runs unmodified vision-language models such as `nvidia/Qwen3.8-27B-NVFP4` without fine-tuning.

## How It Works

1. **Tile-delta streaming (`src/pineapple/protocol.py`, `src/pineapple/server.py`).** Clients stream `32x32` changed screen tiles over WebSocket (`PNAP` v1) instead of resending full screenshots on static frames. If the screen changes abruptly during inference, the client sends `MSG_INTERRUPT` to cancel the stale generation immediately.
2. **Embedded vLLM V1 inference (`src/pineapple/engine.py`).** `pineapple serve --backend vllm-inproc` embeds `AsyncLLM` directly in the server process and uses `DFlash2` speculative decoding, vision-encoder CUDA graphs, and prefix caching on a constant conversation prefix.
3. **Adaptive fast and slow loop (`src/pineapple/backend.py`, `src/pineapple/engine.py`).** Routine turns run in fast S1 mode (no thinking tokens) at `960x544` so they fit inside a `512`-token vision encoder graph. When the model is uncertain about which action verb to pick, repeats an action without visual progress, or revisits a prior screen state, the server automatically escalates to S2 thinking mode at full `1280x720` resolution.
4. **Compact action syntax (`src/pineapple/backend.py`).** Actions use a single-line Python-call syntax on a normalized `0` to `1000` coordinate grid and support `;`-chained sequences of up to four deterministic actions per turn.
   - Pointer: `click(x,y)`, `dbl(x,y)`, `triple(x,y)`, `rclick(x,y)`, `hover(x,y)`, `drag(x1,y1,x2,y2)`, `scroll(x,y,"up"|"down"|"left"|"right",n)`
   - Keyboard and control: `type("text",enter=0,clear=0)`, `key("combo")`, `wait(sec)`, `done("result")`, `fail("reason")`
   - Environment fast paths: `goto("url")` and `back()` in the browser client, `app("Name")` on macOS
   - Optional P-frame mode (`--pframe-mode multiregion`) sends `1` to `3` changed region crops and addresses crop-local coordinates with `@r:x,y` or full-screen coordinates with `@0:x,y`.
5. **Clients (`src/pineapple/clients/`).**
   - `browser.py` drives headless Chromium over CDP using `Page.startScreencast`, main-frame navigation tracking, and animation-aware capture settling.
   - `mac.py` and `mac_helper.swift` drive the native macOS desktop using `ScreenCaptureKit`, `CGEvent`, and app activation by name.

## Benchmarks

Measured on one 96 GB RTX PRO 6000 Blackwell GPU (`g7e.2xlarge`, `us-east-1`) serving unmodified `nvidia/Qwen3.8-27B-NVFP4` with `incoai/Qwen3.8-27B-DFlash2`, driven from a Mac client over the public internet (`~30 ms` round-trip latency). Fine-grained `--prefix-match-unit 64` rows use the [`cx18121/vllm` `dflash-prefix-match-unit`](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) fork patch, while the stock vLLM rows use unmodified upstream `vllm/vllm-openai`.

| Task | Outcome | Wall Clock | Median TTFT | Notes |
|---|---|---:|---:|---|
| `moving_target` (`960x544`, stock vLLM, 25 rounds) | `25/25` hits | `6.92 s` | `109.4 ms` | `234.4 ms` WAN reaction (`189.6 ms` GPU), `214.7` clicks/min |
| `moving_target` (`960x544`, `pmu=64`, 25 rounds) | `25/25` hits | `5.43 s` | `83.2 ms` | `216.3 ms` WAN reaction (`164.3 ms` GPU), `273.5` clicks/min |
| `moving_target` (`768x448`, `pmu=64`, 25 rounds) | `25/25` hits | `5.62 s` | `67.9 ms` | `192.6 ms` WAN reaction (`148.7 ms` GPU), `263.3` clicks/min |
| `shadcn/ui` Tasks filter (`960x544`, `pmu=64`) | Pass | `2.51 s` | `78.1 ms` | `6` steps (`0` S2); `3.00 s` on stock vLLM |
| SauceDemo full checkout (`960x544`, `pmu=64`) | Pass | `13.84 s` | `110.5 ms` | `27` steps (`7` S2); `17.48 s` on stock vLLM |
| GitHub `vllm` bug issues (`960x544`, `pmu=64`) | Pass | `4.39 s` | `78.7 ms` | `6` steps (`0` S2); `6.53 s` on stock vLLM |
| Books to Scrape 5-star Mystery (`960x544`, `pmu=64`) | Pass | `1.50 s` | `76.0 ms` | `5` steps (`0` S2); `1.76 s` on stock vLLM |
| Wikipedia Blackwell specs (`960x544`, `pmu=64`) | Pass | `1.02 s` | `74.3 ms` | `3` steps (`0` S2); `0.91 s` on stock vLLM |
| **All 5 live websites (`960x544` S1 / `1280x720` S2)** | **`5/5` pass** | **`23.26 s`** (`pmu=64`) | — | **`29.68 s`** on stock vLLM (`19.04 s` at `768x448` with `pmu=64`) |
| macOS Notes create and type (stock vLLM) | Pass | `~1.2 s` | `148.8 ms` | `2` steps (`3.08 ms` `ScreenCaptureKit` capture) |

## Quickstart

### Prerequisites

- Python `3.12+` and `uv`
- Local Chromium or Chrome for `pineapple browser`
- Linux CUDA GPU host with vLLM V1 (`0.36+`) for `pineapple serve --backend vllm-inproc` (or any OpenAI-compatible vLLM server for `--backend vllm`)
- On macOS, grant Screen Recording and Accessibility permissions to your terminal for `pineapple mac`

### Install and test

```bash
uv sync
uv run pytest -v
```

### Run the server (GPU host)

```bash
uv run pineapple serve \
  --host 0.0.0.0 --port 8765 \
  --backend vllm-inproc \
  --model nvidia/Qwen3.8-27B-NVFP4 \
  --spec-mode dflash2 \
  --max-model-len 32768
```

For faster multi-turn prefix caching (`~30` to `40 ms` lower TTFT per turn), apply the single-file `DFlashSlidingWindowManager` patch from [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) and pass `--prefix-match-unit 64`. For faster reactive benchmarks, pass `--s1-width 768 --s1-height 448`. To target an external vLLM HTTP server instead of embedding vLLM in process, pass `--backend vllm --vllm-url http://127.0.0.1:8000`.

### Run the browser client

```bash
# Local moving-target reaction benchmark
uv run pineapple browser \
  --server-url ws://<gpu-host>:8765 \
  --task moving_target \
  --action-format compact \
  --stateless \
  --rounds 25

# Live external website
uv run pineapple browser \
  --server-url ws://<gpu-host>:8765 \
  --task url \
  --url https://ui.shadcn.com/examples/tasks \
  --action-format compact \
  --instruction "Filter Status to In Progress and Priority to High, close any open menu, then call done()."
```

### Run the macOS desktop client

```bash
uv run pineapple mac \
  --server-url ws://<gpu-host>:8765 \
  --action-format compact \
  --task "Open Notes, create a new note with Cmd+N, type Hello Pineapple, then call done()."
```

Press `Cmd+Shift+.` at any time to abort a live macOS run.
