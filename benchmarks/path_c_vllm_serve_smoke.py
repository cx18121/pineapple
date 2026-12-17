from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any
import uuid

from PIL import Image
from transformers import AutoProcessor
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.lora.request import LoRARequest
from vllm.v1.engine.async_llm import AsyncLLM

from benchmarks.path_c_multiregion_eval import build_region_tool, cluster_dirty_regions
from benchmarks.path_c_pilot import make_ui_mutation_sample
from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_computer_use_tool,
    build_system_prompt,
    parse_action_args,
    parse_xml_tool_call,
)
from pineapple.engine import build_speculative_config


async def run_one_gen(
    engine: AsyncLLM,
    prompt_str: str,
    images: list[Image.Image],
    lora_req: LoRARequest | None,
    max_tokens: int = 56,
) -> dict[str, Any]:
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    inp = {"prompt": prompt_str, "multi_modal_data": {"image": images}}
    req_id = f"smoke_{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    final_out: Any = None
    async for out in engine.generate(inp, sp, request_id=req_id, lora_request=lora_req):
        final_out = out
        outs = getattr(out, "outputs", None)
        if outs and (getattr(outs[0], "text", "") or getattr(outs[0], "token_ids", None)):
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) if first_tok_t is not None else (t1 - t0)) * 1000.0
    dec_ms = max(0.0, (t1 - t0) * 1000.0 - ttft_ms)
    out0 = final_out.outputs[0]
    text = out0.text or ""
    comp_toks = len(out0.token_ids or [])
    prompt_toks = len(getattr(final_out, "prompt_token_ids", None) or [])
    cached_toks = int(getattr(final_out, "num_cached_tokens", 0) or 0)
    return {
        "text": text,
        "ttft_ms": round(ttft_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "total_ms": round((t1 - t0) * 1000.0, 2),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "dec_tok_s": round(comp_toks / max(1e-4, dec_ms / 1000.0), 1) if comp_toks > 1 else 0.0,
    }


async def run_smoke(args: argparse.Namespace) -> None:
    processor = AutoProcessor.from_pretrained(args.model)
    spec_cfg = build_speculative_config(args.spec_mode, dflash_model=args.dflash_model)

    ea_kwargs: dict[str, Any] = dict(
        model=args.model,
        max_model_len=32768,
        kv_cache_dtype="fp8",
        gpu_memory_utilization=0.90,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        prefix_match_unit=args.prefix_match_unit,
        enable_mamba_shared_prefix_checkpoint=True,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=2,
        speculative_config=spec_cfg,
    )
    t_init = time.perf_counter()
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**ea_kwargs))
    init_s = round(time.perf_counter() - t_init, 1)
    print(f"VLLM_LORA_ENGINE_READY init_s={init_s} spec={args.spec_mode} pmu={args.prefix_match_unit}", flush=True)

    lora_req = LoRARequest("multiregion_pilot", 1, str(args.adapter_dir))
    base_sys = build_system_prompt("tool", "browser")
    mr_sys = base_sys + (
        "\nWhen P-frame changed region crops are shown (Region 1, Region 2, ...), "
        "set region=<id> and emit coordinate=[x, y] in that crop's own [0..1000] scale "
        "(or region=0 for coordinates on the full turn-0 screen)."
    )
    base_tools = [build_computer_use_tool("browser")]
    mr_tools = [build_region_tool()]

    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]
    eval_samples = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(args.eval_size)]

    try:
        # Warmup both base (no LoRA) and LoRA CUDA graphs
        w_img = Image.fromarray(eval_samples[0]["rgb0"])
        w_msgs = [
            {"role": "system", "content": base_sys},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Task: Click button."}]},
        ]
        w_prompt = processor.apply_chat_template(
            w_msgs, tools=base_tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ) + XML_TOOL_PREFILL
        for lr in (None, lora_req, None, lora_req):
            await run_one_gen(engine, w_prompt, [w_img], lr, max_tokens=24)
        print("WARMUP_DONE", flush=True)

        # 1. Multi-turn trajectory TTFT & decode benchmark: 10-step session (I-frame + 9 P-frames)
        # Compare Arm A (Full Frame, no LoRA) vs Arm B (Multi-Region Crop P-Frames, with LoRA)
        async def run_10step(mode: str) -> list[dict[str, Any]]:
            is_mr = mode == "multiregion_lora"
            sys_p = mr_sys if is_mr else base_sys
            tools = mr_tools if is_mr else base_tools
            lr = lora_req if is_mr else None
            msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_p}]
            imgs: list[Image.Image] = []
            # Use a single consistent base canvas (sample 0) with 9 sequential button mutations
            base_rgb = eval_samples[0]["rgb0"]
            rows: list[dict[str, Any]] = []
            for step in range(10):
                if step == 0:
                    cur_img = Image.fromarray(base_rgb)
                    imgs.append(cur_img)
                    msgs.append({
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": "Task: Click each button that appears."}],
                    })
                else:
                    s = eval_samples[step]
                    img1 = Image.fromarray(s["rgb1"])
                    if is_mr:
                        boxes = cluster_dirty_regions(s["dirty_coords"], 1280, 720, tile_size=32, halo=1, merge_gap=2, max_regions=3)
                        crops = [img1.crop((x0, y0, x1, y1)) for (x0, y0, x1, y1) in boxes]
                        imgs.extend(crops)
                        content: list[dict[str, Any]] = []
                        for r_i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
                            nx0, ny0 = round(x0 * 1000 / 1280), round(y0 * 1000 / 720)
                            nx1, ny1 = round(x1 * 1000 / 1280), round(y1 * 1000 / 720)
                            content.append({"type": "text", "text": f"Changed Region {r_i} (global 0-1000 box [{nx0},{ny0}]-[{nx1},{ny1}]):"})
                            content.append({"type": "image"})
                        content.append({"type": "text", "text": f"Task: {s['instruction']} Emit computer_use with region=<1..N> and coordinate=[x, y]."})
                        msgs.append({"role": "user", "content": content})
                    else:
                        imgs.append(img1)
                        msgs.append({
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": f"Task: {s['instruction']} Emit the next computer_use call."}],
                        })

                p_str = processor.apply_chat_template(
                    msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
                ) + XML_TOOL_PREFILL
                r = await run_one_gen(engine, p_str, imgs, lr, max_tokens=48)
                hit_pct = round(100.0 * r["cached_tokens"] / max(1, r["prompt_tokens"]), 1)
                r["step"] = step
                r["cache_hit_pct"] = hit_pct
                rows.append(r)
                print(
                    f"TRAJ10[{mode:16s}] s={step:02d} ptok={r['prompt_tokens']:5d} cached={r['cached_tokens']:5d} ({hit_pct:4.1f}%) "
                    f"ttft={r['ttft_ms']:5.1f}ms dec={r['dec_ms']:5.1f}ms ({r['completion_tokens']:2d}t, {r['dec_tok_s']:5.1f}tok/s)",
                    flush=True,
                )
                # Append synthetic assistant + tool turn for next step (keep prefix monotonic!)
                msgs.append({"role": "assistant", "content": XML_TOOL_PREFILL + r["text"]})
                msgs.append({"role": "tool", "name": "computer_use", "content": "Dispatched left_click."})
            return rows

        traj_full = await run_10step("full_base")
        traj_mr = await run_10step("multiregion_lora")

        # 2. Verify held-out 32-screen accuracy THROUGH NVFP4 + runtime LoRA + DFlash2!
        errs: list[float] = []
        box_hits = 0
        reg_hits = 0
        ttfts_32: list[float] = []
        decs_32: list[float] = []
        tok_s_32: list[float] = []
        for idx, s in enumerate(eval_samples):
            img0 = Image.fromarray(s["rgb0"])
            img1 = Image.fromarray(s["rgb1"])
            boxes = cluster_dirty_regions(s["dirty_coords"], 1280, 720, tile_size=32, halo=1, merge_gap=2, max_regions=3)
            crops = [img1.crop((x0, y0, x1, y1)) for (x0, y0, x1, y1) in boxes]
            content = []
            for r_i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
                nx0, ny0 = round(x0 * 1000 / 1280), round(y0 * 1000 / 720)
                nx1, ny1 = round(x1 * 1000 / 1280), round(y1 * 1000 / 720)
                content.append({"type": "text", "text": f"Changed Region {r_i} (global 0-1000 box [{nx0},{ny0}]-[{nx1},{ny1}]):"})
                content.append({"type": "image"})
            content.append({
                "type": "text",
                "text": "Emit computer_use with region=<1..N> and coordinate=[x, y] inside that region image's [0..1000] frame (or region=0 for the full turn-0 screen).",
            })
            msgs = [
                {"role": "system", "content": mr_sys},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {s['instruction']}"}]},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "name": "computer_use", "content": "Dispatched wait."},
                {"role": "user", "content": content},
            ]
            p_str = processor.apply_chat_template(
                msgs, tools=mr_tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
            ) + XML_TOOL_PREFILL
            r = await run_one_gen(engine, p_str, [img0, *crops], lora_req, max_tokens=48)
            ttfts_32.append(r["ttft_ms"])
            decs_32.append(r["dec_ms"])
            if r["dec_tok_s"] > 0:
                tok_s_32.append(r["dec_tok_s"])

            xml_args = parse_xml_tool_call(XML_TOOL_PREFILL + r["text"])
            target_reg = 0
            for r_i, (bx0, by0, bx1, by1) in enumerate(boxes, start=1):
                if bx0 <= s["gt_x"] <= bx1 and by0 <= s["gt_y"] <= by1:
                    target_reg = r_i
                    break
            pred_x = pred_y = None
            reg_used = -1
            if xml_args and str(xml_args.get("action", "")).strip() == "left_click":
                coord = xml_args.get("coordinate")
                if isinstance(coord, list) and len(coord) >= 2:
                    lx, ly = float(coord[0]), float(coord[1])
                    raw_reg = xml_args.get("region")
                    try:
                        reg_used = int(raw_reg) if raw_reg is not None else 0
                    except Exception:
                        reg_used = 0
                    if 1 <= reg_used <= len(boxes):
                        bx0, by0, bx1, by1 = boxes[reg_used - 1]
                        pred_x = int(round(bx0 + (lx / 1000.0) * (bx1 - bx0)))
                        pred_y = int(round(by0 + (ly / 1000.0) * (by1 - by0)))
                    else:
                        pred_x = int(round(lx * 1280.0 / 1000.0))
                        pred_y = int(round(ly * 720.0 / 1000.0))
            if reg_used == target_reg:
                reg_hits += 1
            bw, bh = (100, 17) if s["archetype"] == "dropdown_option" else (65, 22)
            if pred_x is not None and pred_y is not None:
                err = math.hypot(pred_x - s["gt_x"], pred_y - s["gt_y"])
                if abs(pred_x - s["gt_x"]) <= bw and abs(pred_y - s["gt_y"]) <= bh:
                    box_hits += 1
            else:
                err = 999.0
            errs.append(err)

        valid_errs = [e for e in errs if e < 999.0]
        summary = {
            "model": args.model,
            "spec_mode": args.spec_mode,
            "prefix_match_unit": args.prefix_match_unit,
            "init_s": init_s,
            "traj10_full_base": {
                "p_ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in traj_full[1:]), 1),
                "p_dec_p50_ms": round(statistics.median(r["dec_ms"] for r in traj_full[1:]), 1),
                "p_tok_s_p50": round(statistics.median(r["dec_tok_s"] for r in traj_full[1:] if r["dec_tok_s"] > 0), 1),
                "step9_prompt_tokens": traj_full[-1]["prompt_tokens"],
                "cache_hit_p50_pct": round(statistics.median(r["cache_hit_pct"] for r in traj_full[1:]), 1),
            },
            "traj10_multiregion_lora": {
                "p_ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in traj_mr[1:]), 1),
                "p_dec_p50_ms": round(statistics.median(r["dec_ms"] for r in traj_mr[1:]), 1),
                "p_tok_s_p50": round(statistics.median(r["dec_tok_s"] for r in traj_mr[1:] if r["dec_tok_s"] > 0), 1),
                "step9_prompt_tokens": traj_mr[-1]["prompt_tokens"],
                "cache_hit_p50_pct": round(statistics.median(r["cache_hit_pct"] for r in traj_mr[1:]), 1),
            },
            "eval32_nvfp4_lora": {
                "n": len(eval_samples),
                "err_p50_px": round(statistics.median(valid_errs), 1) if valid_errs else 999.0,
                "err_mean_px": round(statistics.mean(valid_errs), 1) if valid_errs else 999.0,
                "pct_within_5px": round(100.0 * sum(1 for e in valid_errs if e <= 5.0) / len(eval_samples), 1),
                "box_hit_pct": round(100.0 * box_hits / len(eval_samples), 1),
                "reg_acc_pct": round(100.0 * reg_hits / len(eval_samples), 1),
                "dec_p50_ms": round(statistics.median(decs_32), 1),
                "dec_tok_s_p50": round(statistics.median(tok_s_32), 1) if tok_s_32 else 0.0,
            },
            "traj_full_rows": traj_full,
            "traj_mr_rows": traj_mr,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            "VLLM_SMOKE_SUMMARY:",
            json.dumps({k: v for k, v in summary.items() if not k.endswith("_rows")}),
            flush=True,
        )
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
    parser.add_argument("--spec-mode", choices=["dflash2", "mtp", "none"], default="dflash2")
    parser.add_argument("--dflash-model", default="incoai/Qwen3.8-27B-DFlash2")
    parser.add_argument("--prefix-match-unit", type=int, default=64)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run_smoke(args))


if __name__ == "__main__":
    main()
