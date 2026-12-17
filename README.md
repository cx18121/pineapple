# Pineapple

Low-latency streaming runtime for live browser and macOS computer use, built on embedded vLLM V1 (`DFlash2`) and open-weight vision-language models like `nvidia/Qwen3.8-27B-NVFP4`.

- Streams `32x32` changed screen tiles over WebSocket and cancels in-flight turns if the screen changes mid-generation.
- Runs fast no-think turns at `960x544` and escalates to `1280x720` thinking turns only when stuck, repeating, or uncertain.
- Emits single-line chained actions (`click(500,240); type("user"); key("Tab"); type("pass",enter=1)`) across headless Chromium (CDP) and native macOS (`ScreenCaptureKit` / `CGEvent`).

## Benchmarks

One 96 GB RTX PRO 6000 Blackwell (`g7e.2xlarge`, `us-east-1`), `nvidia/Qwen3.8-27B-NVFP4` + `incoai/Qwen3.8-27B-DFlash2`, Mac client over public internet (`~30 ms` RTT):

| Benchmark | Result | Stock vLLM | With `--prefix-match-unit 64`* |
|---|---|---:|---:|
| Moving target (`960x544`, 25 rounds) | `25/25` hits | `234 ms` WAN (`190 ms` GPU) | `216 ms` WAN (`164 ms` GPU) |
| Moving target (`768x448`, 25 rounds) | `25/25` hits | — | `193 ms` WAN (`149 ms` GPU) |
| 5 live websites (`shadcn`, SauceDemo, GitHub, Books, Wikipedia) | `5/5` pass | `29.7 s` total | `23.3 s` (`19.0 s` at `768x448`) |
| macOS Notes (open, new note, type 2 lines) | Pass | `~1.2 s` (`2` steps) | — |

*\*Optional `--prefix-match-unit 64` with `DFlash2` uses the single-file patch on [`cx18121/vllm` (`dflash-prefix-match-unit`)](https://github.com/cx18121/vllm/tree/dflash-prefix-match-unit).*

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
