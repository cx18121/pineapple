from __future__ import annotations

import argparse
import asyncio
from typing import Any
import uuid

import numpy as np
import websockets

from pineapple.backend import MockTargetBackend, SessionBackend, SessionConfig, VLLMBackend
from pineapple.engine import DEFAULT_DFLASH_MODEL, EngineConfig, InProcVLLMBackend
from pineapple.protocol import (
    FullFramePacket,
    MSG_ACTION,
    MSG_ENV_STATE,
    MSG_FULL_FRAME,
    MSG_INTERRUPT,
    MSG_OPEN,
    MSG_READY,
    MSG_TILE_DELTA,
    TileDeltaPacket,
    apply_tile_delta,
    decode_full_frame,
    pack_json_msg,
    unpack_msg,
)


class PineappleServer:
    def __init__(self, backend: SessionBackend) -> None:
        self.backend = backend

    async def handle_client(self, ws: Any) -> None:
        session_id = uuid.uuid4().hex[:12]
        canvas: np.ndarray | None = None
        config: SessionConfig | None = None
        latest_env_state = ""
        pending: tuple[np.ndarray, int, bool, str] | None = None
        pending_event = asyncio.Event()
        stop_event = asyncio.Event()
        active_task: asyncio.Task[None] | None = None
        active_step: asyncio.Task[Any] | None = None

        def cancel_active_step() -> None:
            if active_step is not None and not active_step.done():
                active_step.cancel()

        async def worker() -> None:
            nonlocal pending, active_step
            while not stop_event.is_set():
                await pending_event.wait()
                if stop_event.is_set():
                    break
                pending_event.clear()
                item = pending
                pending = None
                if item is None:
                    continue
                frame_rgb, frame_id, force_think, env_text = item
                active_step = asyncio.create_task(
                    self.backend.step(
                        session_id,
                        frame_rgb,
                        frame_id,
                        force_think,
                        env_state=env_text,
                    )
                )
                try:
                    result = await active_step
                except asyncio.CancelledError:
                    if stop_event.is_set():
                        break
                    continue
                finally:
                    active_step = None
                if not stop_event.is_set():
                    await ws.send(pack_json_msg(MSG_ACTION, result.to_dict()))

        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                msg_type, payload = unpack_msg(bytes(raw))
                if msg_type == MSG_OPEN:
                    config = SessionConfig(
                        width=int(payload["width"]),
                        height=int(payload["height"]),
                        instruction=str(payload["instruction"]),
                        thinking=bool(payload.get("thinking", False)),
                        stateless_single_frame=bool(payload.get("stateless_single_frame", False)),
                        action_format=str(payload.get("action_format", "tool")),
                        os_hint=str(payload.get("os_hint", "browser")),
                        rollover_token_limit=int(payload.get("rollover_token_limit", 48_000)),
                    )
                    canvas = np.zeros((config.height, config.width, 3), dtype=np.uint8)
                    self.backend.open_session(session_id, config)
                    active_task = asyncio.create_task(worker())
                    await ws.send(pack_json_msg(MSG_READY, {"session_id": session_id}))
                elif msg_type == MSG_ENV_STATE:
                    latest_env_state = str(payload.get("state", ""))
                elif msg_type == MSG_FULL_FRAME:
                    assert isinstance(payload, FullFramePacket)
                    assert config is not None
                    canvas = decode_full_frame(payload)
                    pending = (canvas.copy(), payload.frame_id, payload.force_thinking, latest_env_state)
                    cancel_active_step()
                    pending_event.set()
                elif msg_type == MSG_TILE_DELTA:
                    assert isinstance(payload, TileDeltaPacket)
                    assert canvas is not None and config is not None
                    apply_tile_delta(canvas, payload)
                    pending = (canvas.copy(), payload.frame_id, payload.force_thinking, latest_env_state)
                    cancel_active_step()
                    pending_event.set()
                elif msg_type == MSG_INTERRUPT:
                    pending = None
                    cancel_active_step()
        except websockets.ConnectionClosed:
            pass
        finally:
            stop_event.set()
            cancel_active_step()
            pending_event.set()
            if active_task is not None:
                active_task.cancel()
                try:
                    await active_task
                except asyncio.CancelledError:
                    pass
            if config is not None:
                self.backend.close_session(session_id)


async def run_server(host: str, port: int, backend: SessionBackend) -> None:
    srv = PineappleServer(backend)
    try:
        async with websockets.serve(
            srv.handle_client,
            host,
            port,
            max_size=32 * 1024 * 1024,
            ping_interval=30,
            ping_timeout=60,
        ):
            print(f"PINEAPPLE_SERVER_READY ws://{host}:{port}", flush=True)
            await asyncio.Future()
    finally:
        await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", choices=["vllm", "vllm-inproc", "mock"], default="vllm")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
    parser.add_argument("--s1-vllm-url", default=None)
    parser.add_argument("--s1-model", default=None)
    parser.add_argument("--s1-entropy-threshold", type=float, default=0.85)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"], default="low")
    parser.add_argument("--spec-mode", choices=["dflash2", "mtp", "none"], default="dflash2")
    parser.add_argument("--dflash-model", default=DEFAULT_DFLASH_MODEL)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--prefix-match-unit", type=int, default=None)
    parser.add_argument("--mamba-shared-prefix-checkpoint", action="store_true")
    parser.add_argument("--pframe-mode", choices=["off", "multiregion"], default="off")
    parser.add_argument("--pframe-min-crop-px", type=int, default=448)
    parser.add_argument("--pframe-upscale", type=float, default=1.0)
    parser.add_argument("--pframe-include-bounds", action="store_true")
    parser.add_argument("--pframe-max-area-ratio", type=float, default=0.45)
    parser.add_argument("--s1-width", type=int, default=960)
    parser.add_argument("--s1-height", type=int, default=544)
    parser.add_argument("--stateless-regex", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--cudagraph-mm-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-mm-encoder", action="store_true")
    parser.add_argument("--max-prefill-cudagraph-tokens", type=int, default=2048)
    parser.add_argument("--dflash-attn-backend", default="FLASH_ATTN")
    parser.add_argument("--dflash-kv-dtype", default="auto")
    parser.add_argument("--use-replayssm", action="store_true")
    parser.add_argument("--qk-norm-rope-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mm-tensor-ipc", default=None)
    args = parser.parse_args()

    backend: SessionBackend
    if args.backend == "mock":
        backend = MockTargetBackend()
    elif args.backend == "vllm-inproc":
        backend = InProcVLLMBackend(
            EngineConfig(
                model=args.model,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=args.max_num_seqs,
                spec_mode=args.spec_mode,
                dflash_model=args.dflash_model,
                prefix_match_unit=args.prefix_match_unit,
                enable_mamba_shared_prefix_checkpoint=args.mamba_shared_prefix_checkpoint,
                reasoning_effort=args.reasoning_effort,
                s1_entropy_threshold=args.s1_entropy_threshold,
                pframe_mode=args.pframe_mode,
                pframe_min_crop_px=args.pframe_min_crop_px,
                pframe_upscale=args.pframe_upscale,
                pframe_include_bounds=args.pframe_include_bounds,
                pframe_max_area_ratio=args.pframe_max_area_ratio,
                s1_image_width=(args.s1_width if args.s1_width > 0 else None),
                s1_image_height=(args.s1_height if args.s1_height > 0 else None),
                use_stateless_regex=args.stateless_regex,
                lora_path=args.lora_path,
                cudagraph_mm_encoder=args.cudagraph_mm_encoder,
                compile_mm_encoder=args.compile_mm_encoder,
                max_prefill_cudagraph_capture_tokens=args.max_prefill_cudagraph_tokens,
                dflash_attention_backend=args.dflash_attn_backend,
                dflash_kv_cache_dtype=args.dflash_kv_dtype,
                use_replayssm=args.use_replayssm,
                enable_qk_norm_rope_fusion=args.qk_norm_rope_fusion,
                mm_tensor_ipc=args.mm_tensor_ipc,
            )
        )
    else:
        backend = VLLMBackend(
            base_url=args.vllm_url,
            model=args.model,
            s1_base_url=args.s1_vllm_url,
            s1_model=args.s1_model,
            s1_entropy_threshold=args.s1_entropy_threshold,
            reasoning_effort=args.reasoning_effort,
        )

    asyncio.run(run_server(args.host, args.port, backend))


if __name__ == "__main__":
    main()
