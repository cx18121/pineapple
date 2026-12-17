# Pineapple

Low-latency streaming runtime for live browser and macOS computer use, built on embedded vLLM V1 (`DFlash2`) and open-weight vision-language models like `nvidia/Qwen3.8-27B-NVFP4`.

## Optimizations

### Inference

Embedding vLLM V1 `AsyncLLM` inside the WebSocket server removes HTTP and JPEG serialization between screen capture and model execution. Images pass directly through `Renderer.render_cmpl_async()` with per-image `multi_modal_uuids`.

On Blackwell GPUs, `cudagraph_mm_encoder` captures the vision encoder in CUDA graphs, `max_prefill_cudagraph_capture_tokens=2048` lifts the default `512`-token eager-prefill cap, and QK-norm plus RoPE fusion reduces kernel launches. Running `DFlash2` (`k=7`) on `FLASH_ATTN` avoids the eager FlashInfer metadata rebuild on SM120 by updating draft attention metadata in place inside CUDA graphs.

Keeping fast and thinking turns on the same Qwen prompt prefix preserves the KV cache across mode switches. Passing `--prefix-match-unit 64` with [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) lowers multi-turn KV cache granularity from `1,664`-token blocks to `64` tokens.

### Loop and actions

Routine turns (S1, with no thinking tokens) downscale to `960x544` (`510` vision tokens, fitting inside the `512`-token vision graph) or `768x448` (`336` tokens). The server escalates to a full `1280x720` thinking turn (S2) only when action-verb entropy is high (ignoring coordinate-digit jitter), an action repeats without visual progress, or a prior screen state recurs. If an S2 thought hits its token cap before closing, a prefix-cached `\n</think>\n` continuation decodes the action directly.

Actions use a single-line Python-call syntax (`click(500,240); type("user"); key("Tab"); type("pass",enter=1)`) that chains up to `4` deterministic steps per turn, cutting both decode tokens and client-server round-trips. An optional `--pframe-mode multiregion` mode sends `1` to `3` padded crops of changed regions (`@r:x,y` local to crop `r`, or `@0:x,y` on the latest full screen) to reduce KV cache growth under concurrency.

### Streaming and clients

Clients send `32x32` changed screen tiles over WebSocket, transmit zero bytes while the screen is static, and trigger `AsyncLLM.abort()` if the screen jumps mid-generation.

Headless Chromium captures from a CDP `Page.startScreencast` stream, overlaps frame capture with DOM state queries, and waits for CSS transitions only when an element of at least `4,000 px²` is actively animating in `document.getAnimations()`. On macOS, a native Swift helper handles `ScreenCaptureKit` capture (`~3` to `4 ms`), direct `CGEvent` keystrokes for ASCII strings under `200` characters, and frontmost-app checks before executing chained shortcuts.

## Benchmarks

Ran on a single 96 GB RTX PRO 6000 Blackwell GPU (`g7e.2xlarge`, `us-east-1`), `nvidia/Qwen3.8-27B-NVFP4` + `incoai/Qwen3.8-27B-DFlash2`, Mac client over public internet (`~30 ms` RTT):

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
