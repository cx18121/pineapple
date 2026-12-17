from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
from PIL import Image

from pineapple.backend import SessionConfig
from pineapple.engine import EngineConfig, InProcVLLMBackend


ARMS: dict[str, dict[str, Any]] = {
    "0_baseline": {
        "use_mm_uuids": False,
        "disable_video_modality": False,
        "prefix_caching_hash_algo": "sha256",
    },
    "1_uuids_xxhash_shm": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": "torch_shm",
    },
    "2_encoder_cg_prefill2k": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": "torch_shm",
        "cudagraph_mm_encoder": True,
        "max_prefill_cudagraph_capture_tokens": 2048,
    },
    "3_dflash_fa2": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": "torch_shm",
        "dflash_attention_backend": "FLASH_ATTN",
        "dflash_kv_cache_dtype": "auto",
    },
    "4_replayssm": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": "torch_shm",
        "use_replayssm": True,
        "replayssm_buffer_len": 16,
    },
    "5_all_combined": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": "torch_shm",
        "cudagraph_mm_encoder": True,
        "max_prefill_cudagraph_capture_tokens": 2048,
        "dflash_attention_backend": "FLASH_ATTN",
        "dflash_kv_cache_dtype": "auto",
        "use_replayssm": True,
        "replayssm_buffer_len": 16,
        "enable_qk_norm_rope_fusion": True,
    },
    "6_winning_defaults": {
        "use_mm_uuids": True,
        "disable_video_modality": True,
        "prefix_caching_hash_algo": "sha256",
        "mm_tensor_ipc": None,
        "cudagraph_mm_encoder": True,
        "max_prefill_cudagraph_capture_tokens": 2048,
        "dflash_attention_backend": "FLASH_ATTN",
        "dflash_kv_cache_dtype": "auto",
        "use_replayssm": False,
        "enable_qk_norm_rope_fusion": True,
        "pframe_min_crop_px": 448,
        "pframe_max_area_ratio": 0.45,
        "pframe_include_bounds": False,
    },
}


async def run_arm(model: str, frames_dir: Path, arm_name: str, overrides: dict[str, Any]) -> dict[str, Any]:
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(frames_dir.glob("step_*.png"))[:12]]
    if len(frames) < 8:
        raise RuntimeError(f"Need >=8 frames in {frames_dir}, got {len(frames)}")

    cfg = EngineConfig(
        model=model,
        max_model_len=32768,
        kv_cache_dtype="fp8",
        gpu_memory_utilization=0.90,
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        spec_mode="dflash2",
        prefix_match_unit=64,
        enable_mamba_shared_prefix_checkpoint=True,
        reasoning_effort="low",
        pframe_mode="multiregion",
        **overrides,
    )
    t_init = time.perf_counter()
    be = InProcVLLMBackend(cfg)
    init_s = round(time.perf_counter() - t_init, 1)

    try:
        # Warmup stateless + stateful
        be.open_session("w0", SessionConfig(width=1280, height=720, instruction="Click TARGET", stateless_single_frame=True, action_format="compact"))
        for _ in range(3):
            await be.step("w0", frames[0], 0)
        be.close_session("w0")

        # 1. Stateless reaction test (10 frames, measuring pure single-click reaction latency)
        be.open_session("react", SessionConfig(width=1280, height=720, instruction="Click the target button", stateless_single_frame=True, action_format="compact"))
        react_ttfts: list[float] = []
        react_decs: list[float] = []
        react_srvs: list[float] = []
        for i in range(10):
            rgb = frames[i % len(frames)].copy()
            rgb[0, 0] = (i * 37 % 255, 11, 22)
            r = await be.step("react", rgb, i)
            react_ttfts.append(r.ttft_ms)
            react_decs.append(r.decode_ms)
            react_srvs.append(r.server_ms)
        be.close_session("react")

        # 2. Stateful 10-step Multi-Region P-frame trajectory (measuring P-frame TTFT + compact decode)
        be.open_session("traj", SessionConfig(width=1280, height=720, instruction="Complete checkout on Swag Labs.", action_format="compact"))
        traj_rows: list[dict[str, Any]] = []
        for i in range(10):
            r = await be.step("traj", frames[i], i, env_state=f"URL: /step-{i} | Focus: input#f{i}")
            traj_rows.append({
                "step": i,
                "ttft_ms": round(r.ttft_ms, 1),
                "dec_ms": round(r.decode_ms, 1),
                "srv_ms": round(r.server_ms, 1),
                "ptok": r.prompt_tokens,
                "ctok": r.cached_tokens,
                "comp": r.completion_tokens,
                "err": r.raw_error,
            })
        be.close_session("traj")

        # 3. Concurrent c=8 x 6-step benchmark
        for s in range(8):
            be.open_session(f"c{s}", SessionConfig(width=1280, height=720, instruction=f"S{s}: Complete checkout.", action_format="compact"))

        async def run_one_c8(s: int):
            out = []
            for st in range(6):
                rgb = frames[st].copy()
                rgb[0, 0] = (s * 29 % 255, st * 17 % 255, 99)
                out.append(await be.step(f"c{s}", rgb, st, env_state=f"URL: /c{s}-{st}"))
            return out

        tc0 = time.perf_counter()
        c8_res = await asyncio.gather(*[run_one_c8(s) for s in range(8)])
        c8_wall = time.perf_counter() - tc0
        for s in range(8):
            be.close_session(f"c{s}")
        c8_flat = [r for sub in c8_res for r in sub]
        c8_after0 = [r for sub in c8_res for r in sub[1:]]

        after0 = traj_rows[1:]
        res = {
            "arm": arm_name,
            "init_s": init_s,
            "stateless_ttft_p50_ms": round(statistics.median(react_ttfts), 1),
            "stateless_dec_p50_ms": round(statistics.median(react_decs), 1),
            "stateless_srv_p50_ms": round(statistics.median(react_srvs), 1),
            "pframe_ttft_p50_ms": round(statistics.median(x["ttft_ms"] for x in after0), 1),
            "pframe_dec_p50_ms": round(statistics.median(x["dec_ms"] for x in after0), 1),
            "pframe_srv_p50_ms": round(statistics.median(x["srv_ms"] for x in after0), 1),
            "c8_turns_per_s": round(len(c8_flat) / c8_wall, 2),
            "c8_ttft_p50_ms": round(statistics.median(r.ttft_ms for r in c8_after0), 1),
            "errors": sum(1 for x in traj_rows if x["err"]) + sum(1 for r in c8_flat if r.raw_error),
        }
        print(f"ABLATION[{arm_name}]: {json.dumps(res)}", flush=True)
        return res
    finally:
        await be.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=list(ARMS.keys()), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    res = asyncio.run(run_arm(args.model, args.frames_dir, args.arm, ARMS[args.arm]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
