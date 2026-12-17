# Pineapple

Low-latency streaming runtime for live browser and macOS computer use, built on embedded vLLM V1 (`DFlash2`) and open-weight vision-language models like `nvidia/Qwen3.8-27B-NVFP4`.

## Optimizations

- **In-process vLLM V1:** embeds `AsyncLLM` directly in the WebSocket server (no HTTP/JPEG round-trip) using `Renderer.render_cmpl_async()` and per-image `multi_modal_uuids`.
- **CUDA-graphed vision, prefill, and drafting:** enables `cudagraph_mm_encoder`, raises `max_prefill_cudagraph_capture_tokens` to `2048` on Blackwell, enables QK-norm + RoPE fusion, and runs `DFlash2` (`k=7`) on `FLASH_ATTN` so draft decode updates attention metadata in place inside CUDA graphs.
- **Constant-prefix KV caching:** keeps fast S1 (no-think) and S2 (thinking) turns on the same Qwen prompt prefix so KV cache survives mode switches, with optional `--prefix-match-unit 64` via [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) to cache every `64` tokens instead of `1,664`-token blocks.
- **Adaptive dual-resolution S1/S2 loop:** runs routine S1 turns at `960x544` (`510` vision tokens, fitting inside the `512`-token vision graph) or `768x448` (`336` tokens), and escalates to full `1280x720` S2 thinking only on verb uncertainty (ignoring coordinate-digit jitter), stagnant repeats, or state revisits. Truncated S2 thoughts finish with a cached `\n</think>\n` continuation instead of wasting a retry turn.
- **Binary `32x32` tile-delta streaming and preemption:** streams only changed tiles over WebSocket, sends zero bytes when idle, and cancels stale in-flight GPU turns with `AsyncLLM.abort()` if the screen changes mid-generation.
- **Compact chained actions:** emits short single-line Python-call actions (`click(500,240); type("user"); key("Tab"); type("pass",enter=1)`) with up to `4` deterministic steps per turn, cutting both decode tokens and round-trips.
- **Low-overhead browser and macOS clients:** headless Chromium uses CDP `Page.startScreencast`, overlaps capture with DOM state queries, and gates paint settling on active `document.getAnimations()` overlays (`>= 4,000 px²`). macOS uses native Swift `ScreenCaptureKit` (`~3` to `4 ms` capture), direct `CGEvent` keystrokes for ASCII text, and frontmost-verified app switching.
- **Optional multi-region P-frames (`--pframe-mode multiregion`):** clusters dirty tiles into `1` to `3` padded crops (`@r:x,y` crop-local or `@0:x,y` full-screen) for higher multi-tenant KV density.

## Benchmarks

One 96 GB RTX PRO 6000 Blackwell (`g7e.2xlarge`, `us-east-1`), `nvidia/Qwen3.8-27B-NVFP4` + `incoai/Qwen3.8-27B-DFlash2`, Mac client over public internet (`~30 ms` RTT):

| Benchmark | Result | Stock vLLM | With `--prefix-match-unit 64`* |
|---|---|---:|---:|
| Moving target (`960x544`, 25 rounds) | `25/25` hits | `234 ms` WAN (`190 ms` GPU) | `216 ms` WAN (`164 ms` GPU) |
| Moving target (`768x448`, 25 rounds) | `25/25` hits | — | `193 ms` WAN (`149 ms` GPU) |
| 5 live websites (`shadcn`, SauceDemo, GitHub, Books, Wikipedia) | `5/5` pass | `29.7 s` total | `23.3 s` (`19.0 s` at `768x448`) |
| macOS Notes (open, new note, type 2 lines) | Pass | `~1.2 s` (`2` steps) | — |

*\*Requires the single-file patch on [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit).*

## Quickstart

Requires Python `3.12+` and `uv`. Browser runs need local Chromium or Chrome. macOS runs need Screen Recording and Accessibility permissions. `--backend vllm-inproc` needs a Linux CUDA GPU with vLLM V1 (`0.36+`).

```bash
uv sync && uv run pytest -v

# Server (GPU host; add --prefix-match-unit 64 with the fork, or --s1-width 768 --s1-height 448 for max speed)
uv run pineapple serve --host 0.0.0.0 --port 8765 --backend vllm-inproc \
  --model nvidia/Qwen3.8-27B-NVFP4 --spec-mode dflash2 --max-model-len 32768

# Browser benchmark
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task moving_target --stateless --rounds 25

# Live website
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task url \
  --url https://ui.shadcn.com/examples/tasks \
  --instruction "Filter Status to In Progress and Priority to High, close any open menu, then call done()."

# macOS desktop (Cmd+Shift+. aborts)
uv run pineapple mac --server-url ws://<gpu-host>:8765 --action-format compact \
  --task "Open Notes, create a new note with Cmd+N, type Hello Pineapple, then call done()."
```
