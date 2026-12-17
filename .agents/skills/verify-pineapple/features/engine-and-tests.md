# In-process vLLM V1 engine and `pytest` suite

In-process engine (`src/pineapple/engine.py`, `pineapple serve --backend vllm-inproc`) embeds vLLM V1 `AsyncLLM` directly inside `PineappleServer` with zero-copy raw RGB ingestion, lock-free multi-session concurrency, `AsyncLLM.abort(req_id)` on `MSG_INTERRUPT`, `48K` token context rollover, and `DFlash2`/`MTP` speculative decoding, backed by a fast `$0` deterministic `pytest` suite covering protocol, backend, browser, and engine invariants.

## Sub-features

- `eng-cli-dispatch` exposes unified `uv run pineapple <serve|browser|mac>` entrypoints (`src/pineapple/cli.py`).
- `eng-pytest-suite` verifies `32x32` tile-delta roundtrip, `VisualStateTracker` `peek`/`commit`, schema/compound action parsing, constant Qwen3.8 S1/S2 prefix, `48K` rollover, atomic preemption, `AsyncLLM.abort`, `Page.startScreencast`, headless `<select>`, `target="_blank"` auto-attach, `goto`/`go_back`, and workflow settle in `<5 s` offline (`tests/`).
- `eng-inproc-async-llm` runs `InProcVLLMBackend` on a CUDA GPU host (`--backend vllm-inproc --spec-mode dflash2|mtp|none --max-model-len 65536`) passing `PIL.Image.fromarray(canvas_rgb)` through vLLM `Renderer.render_cmpl_async()` with per-image `multi_modal_uuids`, defaulting to `cudagraph_mm_encoder=True`, `max_prefill_cudagraph_capture_tokens=2048`, `dflash_attention_backend="FLASH_ATTN"`, and `enable_qk_norm_rope_fusion=True` (and optional `--pframe-mode multiregion --pframe-min-crop-px 448`).
- `eng-concurrent-abort` runs lock-free per-session `AsyncLLM.generate(req_id)` coroutines and aborts in-flight GPU decode immediately on `MSG_INTERRUPT`.

## How to get to it (user POV)

- Run deterministic tests offline: `uv run pytest -v`
- Inspect CLI help: `uv run pineapple --help` and `uv run pineapple serve --help`
- Launch in-process GPU server (on a Blackwell/CUDA host with vLLM installed): `uv run pineapple serve --backend vllm-inproc --host 0.0.0.0 --port 8765 --model nvidia/Qwen3.8-27B-NVFP4 --spec-mode dflash2 --max-model-len 65536 --reasoning-effort low`

## Driving it with control-pineapple

Preconditions:

- Working directory is `/Users/charliexue/Projects/personal/pineapple` with `uv sync` complete.
- Live `--backend vllm-inproc` additionally requires a Linux CUDA GPU host with vLLM V1 (`0.35+`) installed.

- **Run deterministic `$0` test suite.** Execute `control-pineapple run-tests --run-id "$RUN_ID"`. Exit code is `0`, `artifacts/verify-$RUN_ID/pytest.txt` records all tests passed (including `tests/test_engine.py`, `tests/test_backend.py`, `tests/test_browser.py`, and `tests/test_protocol.py`).
- **Verify `pineapple serve --help` exposes in-process flags.** Run `uv run pineapple serve --help` and confirm `--backend {vllm,vllm-inproc,mock}`, `--spec-mode {dflash2,mtp,none}`, `--prefix-match-unit`, and `--mamba-shared-prefix-checkpoint` appear.
- **Verify live in-process server (CUDA GPU host only).** Start via `control-pineapple start --run-id "$RUN_ID" --backend vllm-inproc -- --spec-mode dflash2 --max-model-len 65536` (or pass `--ws-url ws://<gpu-host>:8765`), run `control-pineapple doctor`, and drive a multi-step browser task confirming `healthy: true`, `cached_tokens > 0` on multi-turn steps, and `0` errors. On macOS without CUDA, report live `--backend vllm-inproc` execution as `verified-unreachable` due to unmet CUDA GPU precondition.
- **Proof.** Retain `artifacts/verify-$RUN_ID/pytest.txt` (and `doctor.json` / task artifacts when a GPU host is present).

## Gotchas

- `InProcVLLMBackend` lazy-imports `vllm` inside `_init_vllm_engine()` so macOS clients and `tests/test_engine.py` run without `torch`/`vllm` installed; invoking `--backend vllm-inproc` on macOS fails with `ModuleNotFoundError: No module named 'vllm'`.
- Python `multiprocessing` `spawn` is forced by vLLM V1 once CUDA initializes; any standalone script instantiating `InProcVLLMBackend` must guard execution under `if __name__ == "__main__":`.
- `InProcVLLMBackend` calls `tokenizer.apply_chat_template()` directly, so stored `tool_calls[].function.arguments` must remain Python `dict`s (`dict_tool_args=True`), unlike HTTP `VLLMBackend` which serializes JSON strings.
