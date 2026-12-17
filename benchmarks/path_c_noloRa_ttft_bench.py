from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
from typing import Any
import uuid

from PIL import Image
from transformers import AutoProcessor
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from benchmarks.path_c_multiregion_eval import cluster_dirty_regions
from benchmarks.path_c_pilot import make_ui_mutation_sample
from pineapple.backend import XML_TOOL_PREFILL, build_computer_use_tool, build_system_prompt
from pineapple.engine import build_speculative_config


async def run_one(engine: AsyncLLM, prompt_str: str, images: list[Image.Image], max_tokens: int = 40) -> dict[str, Any]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    inp = {"prompt": prompt_str, "multi_modal_data": {"image": images}}
    req_id = f"ceil_{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    first_t: float | None = None
    final_out: Any = None
    async for out in engine.generate(inp, sp, request_id=req_id):
        final_out = out
        outs = getattr(out, "outputs", None)
        if outs and (getattr(outs[0], "text", "") or getattr(outs[0], "token_ids", None)):
            if first_t is None:
                first_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft_ms = ((first_t - t0) if first_t is not None else (t1 - t0)) * 1000.0
    dec_ms = max(0.0, (t1 - t0) * 1000.0 - ttft_ms)
    out0 = final_out.outputs[0]
    comp = len(out0.token_ids or [])
    ptok = len(getattr(final_out, "prompt_token_ids", None) or [])
    ctok = int(getattr(final_out, "num_cached_tokens", 0) or 0)
    return {
        "text": out0.text or "",
        "ttft_ms": round(ttft_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "total_ms": round((t1 - t0) * 1000.0, 2),
        "prompt_tokens": ptok,
        "cached_tokens": ctok,
        "uncached_tokens": ptok - ctok,
        "completion_tokens": comp,
        "dec_tok_s": round(comp / max(1e-4, dec_ms / 1000.0), 1) if comp > 1 else 0.0,
    }


async def main_async(out_path: Path) -> None:
    model_name = "nvidia/Qwen3.8-27B-NVFP4"
    processor = AutoProcessor.from_pretrained(model_name)
    spec_cfg = build_speculative_config("dflash2", dflash_model="incoai/Qwen3.8-27B-DFlash2")
    t0 = time.perf_counter()
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model_name,
            max_model_len=32768,
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.90,
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            enable_prefix_caching=True,
            prefix_match_unit=64,
            enable_mamba_shared_prefix_checkpoint=True,
            speculative_config=spec_cfg,
        )
    )
    print(f"NOLORA_ENGINE_READY init_s={time.perf_counter()-t0:.1f}", flush=True)

    sys_p = build_system_prompt("tool", "browser")
    tools = [build_computer_use_tool("browser")]
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]
    samples = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(16)]

    try:
        # Warmup
        w_img = Image.fromarray(samples[0]["rgb0"])
        w_p = processor.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Task: Click."}]}],
            tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) + XML_TOOL_PREFILL
        for _ in range(3):
            await run_one(engine, w_p, [w_img], max_tokens=24)

        async def run_traj(mode: str, steps: int = 12) -> list[dict[str, Any]]:
            is_mr = mode == "multiregion_merged_sim"
            msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_p}]
            imgs: list[Image.Image] = []
            rows: list[dict[str, Any]] = []
            for step in range(steps):
                if step == 0:
                    imgs.append(Image.fromarray(samples[0]["rgb0"]))
                    msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task ({mode}): Click each target."}]})
                else:
                    s = samples[step]
                    img1 = Image.fromarray(s["rgb1"])
                    if is_mr:
                        boxes = cluster_dirty_regions(s["dirty_coords"], 1280, 720, tile_size=32, halo=1, merge_gap=2, max_regions=3)
                        crops = [img1.crop((x0, y0, x1, y1)) for (x0, y0, x1, y1) in boxes]
                        imgs.extend(crops)
                        content: list[dict[str, Any]] = []
                        for r_i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
                            nx0, ny0 = round(x0 * 1000 / 1280), round(y0 * 1000 / 720)
                            nx1, ny1 = round(x1 * 1000 / 1280), round(y1 * 1000 / 720)
                            content.append({"type": "text", "text": f"R{r_i}[{nx0},{ny0},{nx1},{ny1}]:"})
                            content.append({"type": "image"})
                        content.append({"type": "text", "text": "Next action."})
                        msgs.append({"role": "user", "content": content})
                    else:
                        imgs.append(img1)
                        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Next action."}]})
                p_str = processor.apply_chat_template(
                    msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + XML_TOOL_PREFILL
                r = await run_one(engine, p_str, imgs, max_tokens=36)
                r["step"] = step
                r["cache_hit_pct"] = round(100.0 * r["cached_tokens"] / max(1, r["prompt_tokens"]), 1)
                rows.append(r)
                print(
                    f"CEIL[{mode:22s}] s={step:02d} ptok={r['prompt_tokens']:5d} uncached={r['uncached_tokens']:4d} ({r['cache_hit_pct']:4.1f}%) "
                    f"ttft={r['ttft_ms']:5.1f}ms dec={r['dec_ms']:5.1f}ms ({r['dec_tok_s']:5.1f}tok/s)",
                    flush=True,
                )
                msgs.append({"role": "assistant", "content": XML_TOOL_PREFILL + r["text"]})
                msgs.append({"role": "tool", "name": "computer_use", "content": "Dispatched left_click."})
            return rows

        full_rows = await run_traj("full_frame_base", steps=12)
        mr_rows = await run_traj("multiregion_merged_sim", steps=12)

        def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            sub = rows[2:]  # steady state after step 0/1 warmup
            return {
                "ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in sub), 1),
                "dec_p50_ms": round(statistics.median(r["dec_ms"] for r in sub), 1),
                "total_p50_ms": round(statistics.median(r["total_ms"] for r in sub), 1),
                "uncached_p50": round(statistics.median(r["uncached_tokens"] for r in sub), 1),
                "tok_s_p50": round(statistics.median(r["dec_tok_s"] for r in sub if r["dec_tok_s"] > 0), 1),
                "step11_prompt_tokens": rows[-1]["prompt_tokens"],
            }

        summary = {"full_frame": agg(full_rows), "multiregion_merged_sim": agg(mr_rows), "full_rows": full_rows, "mr_rows": mr_rows}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print("CEILING_SUMMARY:", json.dumps({"full_frame": summary["full_frame"], "multiregion_merged_sim": summary["multiregion_merged_sim"]}), flush=True)
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(main_async(args.out))


if __name__ == "__main__":
    main()
