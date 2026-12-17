# Pineapple

Low-latency streaming runtime for live browser and macOS computer use, built on embedded vLLM V1 (`DFlash2`) and open-weight vision-language models like `nvidia/Qwen3.8-27B-NVFP4`.

## Optimizations

Embedding vLLM V1 `AsyncLLM` inside the WebSocket server removes HTTP and JPEG serialization and feeds images through `Renderer.render_cmpl_async()` with per-image `multi_modal_uuids`. On Blackwell, `cudagraph_mm_encoder`, `max_prefill_cudagraph_capture_tokens=2048` (lifting the `512`-token eager cap), QK-norm + RoPE fusion, and `DFlash2` (`k=7`) on `FLASH_ATTN` keep vision, prefill, and in-place draft decode inside CUDA graphs. Keeping fast and thinking turns on the same Qwen prompt prefix preserves KV cache across mode switches, and [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) adds optional `--prefix-match-unit 64` caching (down from `1,664`-token blocks).

Routine turns (S1, no thinking) run at `960x544` (`510` vision tokens) or `768x448` (`336` tokens), escalating to full `1280x720` thinking turns (S2) only on verb uncertainty (ignoring coordinate-digit jitter), stagnant repeats, or state revisits. Truncated S2 thoughts finish via a prefix-cached `\n</think>\n` continuation. Actions use single-line Python calls (`click(500,240); type("user"); key("Tab"); type("pass",enter=1)`) chaining up to `4` steps per turn, with optional `--pframe-mode multiregion` sending `1` to `3` changed-region crops (`@r:x,y` local or `@0:x,y` full screen) for multi-tenant KV density.

Clients stream `32x32` dirty screen tiles over WebSocket, stay silent when idle, and call `AsyncLLM.abort()` if the screen jumps mid-generation. Headless Chromium reads CDP `Page.startScreencast`, overlaps capture with DOM state queries, and settles CSS animations only on animating elements `>= 4,000 px²`. macOS uses native Swift `ScreenCaptureKit` (`~3` to `4 ms` capture), direct `CGEvent` keystrokes for ASCII strings under `200` characters, and frontmost-app verification before chained shortcuts.

## Benchmarks

Ran `nvidia/Qwen3.8-27B-NVFP4` with `incoai/Qwen3.8-27B-DFlash2` on a single 96 GB RTX PRO 6000 Blackwell GPU (`g7e.2xlarge` in `us-east-1`), driven from a Mac client over the public internet (`~30 ms` RTT):

| Benchmark                                                       | Result       |                  Stock vLLM |   With `--prefix-match-unit 64`* |
| --------------------------------------------------------------- | ------------ | --------------------------: | -------------------------------: |
| Moving target (`960x544`, 25 rounds)                            | `25/25` hits | `234 ms` WAN (`190 ms` GPU) |      `216 ms` WAN (`164 ms` GPU) |
| Moving target (`768x448`, 25 rounds)                            | `25/25` hits |                           — |      `193 ms` WAN (`149 ms` GPU) |
| 5 live websites (`shadcn`, SauceDemo, GitHub, Books, Wikipedia) | `5/5` pass   |              `29.7 s` total | `23.3 s` (`19.0 s` at `768x448`) |
| macOS Notes (open, new note, type 2 lines)                      | Pass         |        `~1.2 s` (`2` steps) |                                — |

_\*Requires the single-file patch on [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit)._

## Quickstart

Requires Python `3.12+` and `uv`. Browser use requires local Chromium or Chrome installation and macOS computer use requires Screen Recording and Accessibility permissions. `--backend vllm-inproc` requires a Linux CUDA GPU with vLLM V1 (`0.36+`).

```bash
uv sync && uv run pytest -v

# Run on GPU host (add --prefix-match-unit 64 if using forked vllm, or --s1-width 768 --s1-height 448 for max speed but decreased accuracy)
uv run pineapple serve --host 0.0.0.0 --port 8765 --backend vllm-inproc \
  --model nvidia/Qwen3.8-27B-NVFP4 --spec-mode dflash2 --max-model-len 32768

# Browser benchmark
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task moving_target --stateless --rounds 25

# browser use task
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task url \
  --url https://ui.shadcn.com/examples/tasks \
  --instruction "Filter Status to In Progress and Priority to High, close any open menu, then call done()."

# macOS computer use task (Cmd+Shift+. to abort)
uv run pineapple mac --server-url ws://<gpu-host>:8765 --action-format compact \
  --task "Open Notes, create a new note with Cmd+N, type Hello Pineapple, then call done()."
```
