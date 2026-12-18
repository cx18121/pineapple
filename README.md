Pineapple is a low-latency streaming runtime for live browser and macOS computer use, built on embedded vLLM V1 (`DFlash2`) and open-weight vision-language models like `nvidia/Qwen3.8-27B-NVFP4`.

## Optimizations

The server runs vLLM V1 in process instead of over HTTP, avoiding per-frame HTTP and JPEG encoding overhead. On Blackwell, the vision encoder, prompt prefill (up to `2048` tokens), and `DFlash2` speculative drafting all run inside CUDA graphs. Fast and thinking turns share the same prompt prefix so the KV cache stays warm across mode switches, and [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit) adds optional `--prefix-match-unit 64` caching so multi-turn prompts reuse cache every `64` tokens instead of every `1,664` tokens.

Routine turns run without thinking tokens at `960x544` (or `768x448` for faster reactive tasks). The server escalates to a full `1280x720` thinking turn only when the model is uncertain about which action to take (measured on the action verb, not click coordinates), repeats an action without visual progress, or revisits a previous screen state. Actions use short single-line Python calls (`click(500,240); type("user"); key("Tab"); type("pass",enter=1)`) that chain up to `4` deterministic steps per turn, cutting decode tokens and round-trips. An optional `--pframe-mode multiregion` mode sends only cropped changed regions instead of full frames to reduce KV cache usage under concurrent sessions.

Clients stream only `32x32` changed screen tiles over WebSocket, send nothing while the screen is idle, and cancel in-flight generations if the screen changes mid-turn. The browser client captures headless Chromium frames over CDP screencast and waits for page animations only when a large overlay or menu is animating. The macOS client uses a native Swift helper (`ScreenCaptureKit` and `CGEvent`) for low-latency capture, direct ASCII keystrokes, and verifying app focus before chained shortcuts.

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

# run on GPU host (add --prefix-match-unit 64 if using forked vllm, or --s1-width 768 --s1-height 448 for max speed but decreased accuracy)
uv run pineapple serve --host 0.0.0.0 --port 8765 --backend vllm-inproc \
  --model nvidia/Qwen3.8-27B-NVFP4 --spec-mode dflash2 --max-model-len 32768

# browser benchmark
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task moving_target --stateless --rounds 25

# browser use task
uv run pineapple browser --server-url ws://<gpu-host>:8765 --task url \
  --url https://ui.shadcn.com/examples/tasks \
  --instruction "Filter Status to In Progress and Priority to High, close any open menu, then call done()."

# macOS computer use task (Cmd+Shift+. to abort)
uv run pineapple mac --server-url ws://<gpu-host>:8765 --action-format compact \
  --task "Open Notes, create a new note with Cmd+N, type Hello Pineapple, then call done()."
```
