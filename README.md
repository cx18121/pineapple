# Pineapple

Open-weight streaming computer-use and browser-use runtime built around embedded vLLM V1 (`AsyncLLM`), binary `32x32` tile-delta streaming (`PNAP`), a zero-retrain orthogonal compact action DSL, and native headless Chromium CDP + macOS (`ScreenCaptureKit` / `CGEvent`) clients.

## Architecture

- **Binary tile-delta transport (`src/pineapple/protocol.py`, `src/pineapple/server.py`):** Streams `32x32` dirty-tile deltas (`PNAP` v1) over WebSocket with zero-traffic idle suppression, `16x16` visual-state tracking (`VisualStateTracker`), and mid-turn `MSG_INTERRUPT` preemption.
- **Embedded in-process vLLM V1 engine (`src/pineapple/engine.py`):** Runs `AsyncLLM` directly inside `PineappleServer` (`--backend vllm-inproc`) using `Renderer.render_cmpl_async()`, per-image `multi_modal_uuids`, `48K` context rollover, single-model Qwen3.8 S1/S2 adaptive escalation on a constant KV prefix, and `DFlash2` (`k=7`) speculative decoding.
- **Verified native vLLM `0.36` `sm_120` defaults (`EngineConfig`):**
  - Enabled by default: `cudagraph_mm_encoder=True` (`[64, 128, 256, 512, 1024]`), `max_prefill_cudagraph_capture_tokens=2048`, `dflash_attention_backend="FLASH_ATTN"` + `dflash_kv_cache_dtype="auto"`, `enable_qk_norm_rope_fusion=True`, `limit_mm_per_prompt={"video": 0}`, `prefix_caching_hash_algo="sha256"`.
  - Disabled by default after `c=8` ablation: `mm_tensor_ipc="torch_shm"` (`-18.5%` `c=8` throughput) and `use_replayssm=True` (`+54%` `c=8` TTFT from Triton fallback and `2048`-token block bump).
  - Pairs with [`cx18121/vllm@1824f14`](https://github.com/cx18121/vllm) to enable `--prefix-match-unit 64` inside `DFlashSlidingWindowManager` (`92.4%` prefix cache hit rate vs `1,664`-token blocks).
- **Zero-retrain orthogonal compact action DSL (`src/pineapple/backend.py`):**
  - Runs directly on unmodified `nvidia/Qwen3.8-27B-NVFP4` with no LoRA fine-tuning or re-quantization required when adding/editing actions or upgrading models.
  - Pointer (global `x,y` on `0..1000`, or `@r:x,y` / `@0:x,y` when `--pframe-mode multiregion` is enabled): `click`, `dbl`, `triple`, `rclick`, `hover`, `drag`, `scroll(x,y,"up"|"down"|"left"|"right",n)`.
  - Keyboard & control: `type("text",enter=0,clear=0)`, `key("combo")`, `wait(sec)`, `done("result")`, `fail("reason")`, plus environment verbs `goto("url")`, `back()` (browser) and `app("Name")` (macOS).
  - Supports `;`-separated compound chaining (`1..4` deterministic actions per turn).
- **Opt-in Multi-Region P-frames (`src/pineapple/pframe.py`):** Clusters dirty tiles into `1..3` padded crops (`--pframe-mode multiregion --pframe-min-crop-px 448`), reaching `54–61 ms` TTFT and `100%` zero-shot crop box-hit accuracy for higher multi-tenant KV density.
- **Adaptive dual-resolution S1 / S2 & verb-only entropy (`src/pineapple/engine.py`, `src/pineapple/backend.py`):** S1 full-frame turns default to `960×544` (`510` visual tokens, fitting strictly inside the `512`-token ViT CUDA graph bucket; `--s1-width 768 --s1-height 448` drops reactive TTFT to `67.9 ms`), while S2 thinking turns automatically use full `1280×720` resolution. `token_entropy_stats()` excludes coordinate digits and quoted text so spatial jitter does not trigger false S2 turns.
- **Clients (`src/pineapple/clients/`):**
  - `browser.py`: Headless Chromium CDP `Page.startScreencast` ring buffer, honest main-frame navigation tracking, concurrent capture + `env_state` overlap, and overlay-only `document.getAnimations()` paint settling (`>= 4,000 px²` targets).
  - `mac.py` + `mac_helper.swift`: Native macOS `ScreenCaptureKit`, `CGEvent`, `NSPasteboard`, and `OPEN_APP`.

## Benchmarks (1x 96 GB RTX PRO 6000 Blackwell, Unmodified `nvidia/Qwen3.8-27B-NVFP4`)

| Workload | Result | Latency / Wall Clock | Notes |
|---|---|---|---|
| `moving_target` (`960×544`, 25 rounds, WAN) | `25/25` hits (`0` misses) | `5.43 s` (`273.5/min`), `216.3 ms` p50 WAN (`164.3 ms` GPU) | `83.2 ms` TTFT + `81.1 ms` decode |
| `moving_target` (`768×448`, 25 rounds, WAN) | `25/25` hits (`0` misses) | `5.62 s` (`263.3/min`), `192.6 ms` p50 WAN (`148.7 ms` GPU, `157.8 ms` min) | `67.9 ms` TTFT + `80.9 ms` decode |
| `shadcn_tasks` (live) | PASS | `2.51 s` (`6` steps, `0` S2) | `78.1 ms` TTFT, `6.8x` vs initial `17.07 s` |
| `saucedemo` (live) | PASS | `13.84 s` (`27` steps, `7` S2) | Full login, sort, cart, checkout |
| `github_issues` (live) | PASS | `4.39 s` (`6` steps, `0` S2) | `-59.7%` vs `10.89 s` (`78.7 ms` TTFT) |
| `books_mystery` (live) | PASS | `1.50 s` (`5` steps, `0` S2) | `-38.7%` vs `2.45 s` (`76.0 ms` TTFT) |
| `wiki_blackwell` (live) | PASS | `1.02 s` (`3` steps, `0` S2) | `74.3 ms` TTFT, `Blackwell dies` table |
| **5 Live Websites Total** | **`5/5` PASS** | **`23.26 s` total** | Down `57.3%` vs Lever 1 (`54.52 s`) |
| `17`-verb zero-shot compliance | `17/17` (`100%`) | — | Includes 4-step chain + unseen verb |

## Quickstart

```bash
# Install and run offline unit + headless Chromium tests
uv sync
uv run pytest -v

# Start in-process vLLM server (on CUDA GPU host with vLLM 0.36+)
uv run pineapple serve \
  --host 0.0.0.0 --port 8765 \
  --backend vllm-inproc \
  --model nvidia/Qwen3.8-27B-NVFP4 \
  --spec-mode dflash2 \
  --prefix-match-unit 64 \
  --max-model-len 32768

# Run headless Chromium browser client
uv run pineapple browser \
  --server-url ws://<gpu-host>:8765 \
  --task moving_target \
  --action-format compact \
  --stateless \
  --rounds 25

# Run native macOS desktop client
uv run pineapple mac \
  --server-url ws://<gpu-host>:8765 \
  --action-format compact \
  --task "Open Notes and create a new note titled Demo"
```
