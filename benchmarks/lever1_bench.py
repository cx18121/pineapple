from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image

from pineapple.backend import SessionConfig
from pineapple.engine import EngineConfig, InProcVLLMBackend


def load_frames(frames_dir: Path, count: int) -> list[np.ndarray]:
    raw_frames = sorted(frames_dir.glob("*.jpg"))
    if not raw_frames:
        raise FileNotFoundError(f"No *.jpg frames found in {frames_dir}")
    rgbs: list[np.ndarray] = []
    for i in range(count):
        arr = np.asarray(Image.open(raw_frames[i % len(raw_frames)]).convert("RGB")).copy()
        arr[0:8, 0:8] = (i * 10 + 5) % 255
        rgbs.append(arr)
    return rgbs


async def run_bench(args: argparse.Namespace) -> dict:
    rgbs = load_frames(args.frames_dir, args.steps)
    cfg = EngineConfig(
        model=args.model,
        max_model_len=args.max_model_len,
        kv_cache_dtype="fp8",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        spec_mode=args.spec_mode,
        prefix_match_unit=args.prefix_match_unit,
        enable_mamba_shared_prefix_checkpoint=args.mamba_shared_prefix_checkpoint,
        reasoning_effort=args.reasoning_effort,
    )
    t_init = time.perf_counter()
    be = InProcVLLMBackend(cfg)
    init_s = round(time.perf_counter() - t_init, 1)
    print(
        f"INPROC_ENGINE_READY label={args.label} init_s={init_s} spec={args.spec_mode} pmu={args.prefix_match_unit}",
        flush=True,
    )

    try:
        be.open_session(
            "warm",
            SessionConfig(width=1280, height=832, instruction="Open Helium", stateless_single_frame=True, os_hint="macos"),
        )
        for _ in range(2):
            await be.step("warm", rgbs[0], 0)
        be.close_session("warm")

        be.open_session(
            "traj",
            SessionConfig(
                width=1280,
                height=832,
                instruction="Check GitHub vLLM releases and save a summary in Apple Notes.",
                os_hint="macos",
                rollover_token_limit=48_000,
            ),
        )
        traj: list[dict] = []
        s2_steps = {0, 8, 16, 24}
        for step in range(args.steps):
            r = await be.step(
                "traj",
                rgbs[step],
                step,
                force_thinking=(step in s2_steps),
                env_state=f"Active app: Helium | Step {step}",
            )
            hit_pct = round(100.0 * r.cached_tokens / max(1, r.prompt_tokens), 1)
            row = {
                "step": step,
                "mode": "S2" if r.thinking_used else "S1",
                "prompt_tokens": r.prompt_tokens,
                "cached_tokens": r.cached_tokens,
                "cache_hit_pct": hit_pct,
                "completion_tokens": r.completion_tokens,
                "ttft_ms": round(r.ttft_ms, 1),
                "decode_ms": round(r.decode_ms, 1),
                "server_ms": round(r.server_ms, 1),
                "action": r.action,
                "raw_error": r.raw_error,
            }
            traj.append(row)
            print(
                f"TRAJ[{args.label}] s={step:02d} {row['mode']} ptok={row['prompt_tokens']:5d} "
                f"cached={row['cached_tokens']:5d} ({hit_pct:4.1f}%) ttft={row['ttft_ms']:5.1f}ms "
                f"dec={row['decode_ms']:5.1f}ms srv={row['server_ms']:5.1f}ms act={row['action']}",
                flush=True,
            )
        be.close_session("traj")

        for i in range(8):
            be.open_session(f"c8_{i}", SessionConfig(width=1280, height=832, instruction=f"Click item {i}", os_hint="browser"))
        tc0 = time.perf_counter()
        c8_res = await asyncio.gather(*[be.step(f"c8_{i}", rgbs[i % len(rgbs)], 0) for i in range(8)])
        c8_wall = time.perf_counter() - tc0
        for i in range(8):
            be.close_session(f"c8_{i}")

        be.open_session("ab", SessionConfig(width=1280, height=832, instruction="Click the first button on screen", os_hint="macos"))
        t_ab0 = time.perf_counter()
        task = asyncio.create_task(be.step("ab", rgbs[0], 0, force_thinking=True))
        await asyncio.sleep(0.15)
        task.cancel()
        cancelled_ok = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled_ok = True
        ab_ms = round((time.perf_counter() - t_ab0) * 1000.0, 1)
        sess_ab = be._sessions["ab"]
        assert cancelled_ok and len(sess_ab.images) == 0 and sess_ab.step_count == 0
        r_after = await be.step("ab", rgbs[1], 1)
        be.close_session("ab")

        s1_ttfts = [x["ttft_ms"] for x in traj[1:] if x["mode"] == "S1"]
        s2_ttfts = [x["ttft_ms"] for x in traj[1:] if x["mode"] == "S2"]
        s1_decs = [x["decode_ms"] for x in traj[1:] if x["mode"] == "S1"]
        s2_decs = [x["decode_ms"] for x in traj[1:] if x["mode"] == "S2"]
        hits_after_0 = [x["cache_hit_pct"] for x in traj[1:]]
        summary = {
            "label": args.label,
            "model": args.model,
            "spec_mode": args.spec_mode,
            "prefix_match_unit": args.prefix_match_unit,
            "mamba_shared_prefix_checkpoint": args.mamba_shared_prefix_checkpoint,
            "init_s": init_s,
            "step0_ttft_ms": traj[0]["ttft_ms"],
            "step1_ttft_ms": traj[1]["ttft_ms"] if len(traj) > 1 else traj[0]["ttft_ms"],
            "step_last_ttft_ms": traj[-1]["ttft_ms"],
            "s1_ttft_p50_ms": round(statistics.median(s1_ttfts), 1) if s1_ttfts else 0.0,
            "s2_ttft_p50_ms": round(statistics.median(s2_ttfts), 1) if s2_ttfts else 0.0,
            "s1_dec_p50_ms": round(statistics.median(s1_decs), 1) if s1_decs else 0.0,
            "s2_dec_p50_ms": round(statistics.median(s2_decs), 1) if s2_decs else 0.0,
            "cache_hit_p50_pct": round(statistics.median(hits_after_0), 1) if hits_after_0 else 0.0,
            "cache_hit_last_pct": traj[-1]["cache_hit_pct"],
            "c8_ok": len(c8_res) == 8 and all(not x.raw_error for x in c8_res),
            "c8_turns_per_s": round(8.0 / c8_wall, 2),
            "abort_ok": cancelled_ok and not r_after.raw_error,
            "abort_cancelled": cancelled_ok,
            "abort_after_action": r_after.action,
            "abort_after_raw_error": r_after.raw_error,
            "abort_ms": ab_ms,
            "traj": traj,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print("BENCH_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "traj"}), flush=True)
        return summary
    finally:
        await be.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
    parser.add_argument("--spec-mode", choices=["dflash2", "mtp", "none"], default="dflash2")
    parser.add_argument("--prefix-match-unit", type=int, default=None)
    parser.add_argument("--mamba-shared-prefix-checkpoint", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"], default="low")
    args = parser.parse_args()
    asyncio.run(run_bench(args))


if __name__ == "__main__":
    main()
