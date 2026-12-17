from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from benchmarks.path_c_pilot import make_ui_mutation_sample
from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_computer_use_tool,
    build_system_prompt,
    parse_action_args,
    parse_xml_tool_call,
)


def cluster_dirty_regions(
    dirty_coords: list[tuple[int, int]],
    width: int,
    height: int,
    tile_size: int = 32,
    halo: int = 1,
    merge_gap: int = 2,
    max_regions: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Cluster dirty 32x32 tiles into 1..max_regions tight pixel boxes (x0, y0, x1, y1)."""
    if not dirty_coords:
        return []
    tiles_w = math.ceil(width / tile_size)
    tiles_h = math.ceil(height / tile_size)
    dirty_set = {(ty, tx) for ty, tx in dirty_coords if 0 <= ty < tiles_h and 0 <= tx < tiles_w}
    visited: set[tuple[int, int]] = set()
    boxes: list[list[int]] = []

    for seed in sorted(dirty_set):
        if seed in visited:
            continue
        q = deque([seed])
        visited.add(seed)
        min_ty = max_ty = seed[0]
        min_tx = max_tx = seed[1]
        while q:
            cy, cx = q.popleft()
            min_ty = min(min_ty, cy); max_ty = max(max_ty, cy)
            min_tx = min(min_tx, cx); max_tx = max(max_tx, cx)
            for dy in range(-merge_gap, merge_gap + 1):
                for dx in range(-merge_gap, merge_gap + 1):
                    nb = (cy + dy, cx + dx)
                    if nb in dirty_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        boxes.append([
            max(0, min_tx - halo),
            max(0, min_ty - halo),
            min(tiles_w, max_tx + halo + 1),
            min(tiles_h, max_ty + halo + 1),
        ])

    # Iteratively merge overlapping or adjacent expanded boxes
    changed = True
    while changed:
        changed = False
        out: list[list[int]] = []
        for b in boxes:
            merged = False
            for o in out:
                if not (b[2] < o[0] or o[2] < b[0] or b[3] < o[1] or o[3] < b[1]):
                    o[0] = min(o[0], b[0]); o[1] = min(o[1], b[1])
                    o[2] = max(o[2], b[2]); o[3] = max(o[3], b[3])
                    merged = True
                    changed = True
                    break
            if not merged:
                out.append(b)
        boxes = out

    # If > max_regions, keep largest boxes (or merge smallest closest pair)
    while len(boxes) > max_regions:
        best_pair = (0, 1)
        best_area = 10**9
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ux0 = min(boxes[i][0], boxes[j][0]); uy0 = min(boxes[i][1], boxes[j][1])
                ux1 = max(boxes[i][2], boxes[j][2]); uy1 = max(boxes[i][3], boxes[j][3])
                area = (ux1 - ux0) * (uy1 - uy0)
                if area < best_area:
                    best_area = area
                    best_pair = (i, j)
        i, j = best_pair
        b = [
            min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1]),
            max(boxes[i][2], boxes[j][2]), max(boxes[i][3], boxes[j][3]),
        ]
        boxes = [boxes[k] for k in range(len(boxes)) if k not in (i, j)] + [b]

    # Sort top-to-bottom, left-to-right and convert to exact pixel coordinates (aligned to 32px)
    boxes.sort(key=lambda b: (b[1], b[0]))
    px_boxes: list[tuple[int, int, int, int]] = []
    for tx0, ty0, tx1, ty1 in boxes:
        x0 = tx0 * tile_size
        y0 = ty0 * tile_size
        x1 = min(width, tx1 * tile_size)
        y1 = min(height, ty1 * tile_size)
        # Ensure minimum 64x64 crop so ViT merge_size=2 gets >= 2x2 merged tokens
        if x1 - x0 < 64:
            x0 = max(0, min(width - 64, x0))
            x1 = min(width, x0 + 64)
        if y1 - y0 < 64:
            y0 = max(0, min(height - 64, y0))
            y1 = min(height, y0 + 64)
        px_boxes.append((x0, y0, x1, y1))
    return px_boxes


def build_region_tool() -> dict[str, Any]:
    tool = json.loads(json.dumps(build_computer_use_tool("browser")))
    props = tool["function"]["parameters"]["properties"]
    props["region"] = {
        "type": "integer",
        "description": (
            "Which image coordinate frame 'coordinate' refers to: "
            "0 = the full screen from turn 0; 1, 2, ... = the corresponding cropped changed region image on this turn "
            "(coordinates in [0..1000] relative to that region image)."
        ),
    }
    return tool


@torch.inference_mode()
def run_generate(
    model: Qwen3_5ForConditionalGeneration,
    processor: Any,
    messages: list[dict[str, Any]],
    images: list[Image.Image],
    tools: list[dict[str, Any]],
) -> tuple[str, int]:
    device = next(model.parameters()).device
    prompt_str = processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ) + XML_TOOL_PREFILL
    proc = processor(text=[prompt_str], images=images, return_tensors="pt").to(device)
    grid = proc["image_grid_thw"]
    merge = int(model.config.vision_config.spatial_merge_size)
    # Count visual tokens on Turn 1 (everything after Turn 0 image)
    p_toks = int((grid[1:].prod(dim=-1) // (merge * merge)).sum().item()) if grid.shape[0] > 1 else 0

    out_ids = model.generate(
        **proc,
        max_new_tokens=44,
        do_sample=False,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    gen_ids = out_ids[0, proc["input_ids"].shape[1] :]
    raw = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
    return XML_TOOL_PREFILL + raw, p_toks


def eval_arm(
    model: Qwen3_5ForConditionalGeneration,
    processor: Any,
    samples: list[dict[str, Any]],
    arm: str,
) -> dict[str, Any]:
    sys_prompt = build_system_prompt("tool", "browser")
    base_tools = [build_computer_use_tool("browser")]
    region_tools = [build_region_tool()]
    if arm == "crop_local_mapped":
        sys_prompt += (
            "\nWhen P-frame changed region crops are shown (Region 1, Region 2, ...), "
            "set region=<id> and emit coordinate=[x, y] in that crop's own [0..1000] scale "
            "(or region=0 for coordinates on the full turn-0 screen)."
        )

    errs: list[float] = []
    left_dx: list[float] = []
    right_dx: list[float] = []
    dy_list: list[float] = []
    p_toks_list: list[int] = []
    valid = 0
    rows: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        img0 = Image.fromarray(s["rgb0"])
        img1 = Image.fromarray(s["rgb1"])
        boxes = cluster_dirty_regions(s["dirty_coords"], 1280, 720, tile_size=32, halo=1, merge_gap=2, max_regions=3)

        if arm == "full_frame":
            images = [img0, img1]
            turn1_content: list[dict[str, Any]] = [
                {"type": "image"},
                {"type": "text", "text": "Current screen. Emit the next computer_use call."},
            ]
            tools = base_tools
        else:
            crops = [img1.crop((x0, y0, x1, y1)) for (x0, y0, x1, y1) in boxes]
            images = [img0, *crops]
            turn1_content = []
            for r_i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
                nx0 = round(x0 * 1000.0 / 1280.0)
                ny0 = round(y0 * 1000.0 / 720.0)
                nx1 = round(x1 * 1000.0 / 1280.0)
                ny1 = round(y1 * 1000.0 / 720.0)
                turn1_content.append({
                    "type": "text",
                    "text": f"Changed Region {r_i} (global 0-1000 box [{nx0},{ny0}]-[{nx1},{ny1}]):",
                })
                turn1_content.append({"type": "image"})
            if arm == "crop_global":
                turn1_content.append({
                    "type": "text",
                    "text": "Using the changed region(s) and their global [x0,y0]-[x1,y1] coordinates, emit the next computer_use call in full-screen [0..1000] coordinates.",
                })
                tools = base_tools
            else:
                turn1_content.append({
                    "type": "text",
                    "text": "Emit computer_use with region=<1..N> and coordinate=[x, y] inside that region image's [0..1000] frame (or region=0 for the full turn-0 screen).",
                })
                tools = region_tools

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {s['instruction']}"}]},
            {
                "role": "assistant",
                "content": "<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n</function>\n</tool_call>",
            },
            {"role": "tool", "name": "computer_use", "content": "Dispatched wait."},
            {"role": "user", "content": turn1_content},
        ]

        full_xml, p_toks = run_generate(model, processor, messages, images, tools)
        p_toks_list.append(p_toks)
        xml_args = parse_xml_tool_call(full_xml)
        pred_x = pred_y = None
        reg_used = 0
        if xml_args and str(xml_args.get("action", "")).strip() == "left_click":
            coord = xml_args.get("coordinate")
            if isinstance(coord, list) and len(coord) >= 2:
                lx, ly = float(coord[0]), float(coord[1])
                if arm == "crop_local_mapped":
                    raw_reg = xml_args.get("region")
                    try:
                        reg_used = int(raw_reg) if raw_reg is not None else (1 if len(boxes) == 1 else 0)
                    except Exception:
                        reg_used = 1 if len(boxes) == 1 else 0
                    if 1 <= reg_used <= len(boxes):
                        bx0, by0, bx1, by1 = boxes[reg_used - 1]
                        pred_x = int(round(bx0 + (lx / 1000.0) * (bx1 - bx0)))
                        pred_y = int(round(by0 + (ly / 1000.0) * (by1 - by0)))
                    else:
                        pred_x = int(round(lx * 1280.0 / 1000.0))
                        pred_y = int(round(ly * 720.0 / 1000.0))
                else:
                    parsed = parse_action_args(xml_args, 1280, 720, idx)
                    pred_x, pred_y = parsed.x, parsed.y

        if pred_x is not None and pred_y is not None:
            valid += 1
            dx = float(pred_x - s["gt_x"])
            dy = float(pred_y - s["gt_y"])
            err = math.hypot(dx, dy)
            errs.append(err)
            dy_list.append(dy)
            if s["gt_x"] >= 640:
                right_dx.append(dx)
            else:
                left_dx.append(dx)
        else:
            dx = dy = err = 999.0

        rows.append({
            "idx": idx,
            "archetype": s["archetype"],
            "n_regions": len(boxes),
            "reg_used": reg_used,
            "p_tokens": p_toks,
            "gt": [s["gt_x"], s["gt_y"]],
            "pred": [pred_x, pred_y] if pred_x is not None else None,
            "err_px": round(err, 1),
        })

    summary = {
        "arm": arm,
        "valid": valid,
        "total": len(samples),
        "p_tokens_mean": round(statistics.mean(p_toks_list), 1),
        "err_p50_px": round(statistics.median(errs), 1) if errs else 999.0,
        "err_mean_px": round(statistics.mean(errs), 1) if errs else 999.0,
        "left_dx_mean": round(statistics.mean(left_dx), 1) if left_dx else 999.0,
        "right_dx_mean": round(statistics.mean(right_dx), 1) if right_dx else 999.0,
        "dy_mean": round(statistics.mean(dy_list), 1) if dy_list else 999.0,
        "pct_within_5px": round(100.0 * sum(1 for e in errs if e <= 5.0) / len(samples), 1),
        "pct_within_10px": round(100.0 * sum(1 for e in errs if e <= 10.0) / len(samples), 1),
        "pct_within_30px": round(100.0 * sum(1 for e in errs if e <= 30.0) / len(samples), 1),
    }
    print(f"MULTIREGION_ARM[{arm}]: {json.dumps(summary)}", flush=True)
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"MODEL_READY load_s={time.perf_counter()-t0:.1f}", flush=True)

    # Exact same 32 held-out eval screens as Pilot 2C (all 4 archetypes including multi_region!)
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]
    samples = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(args.eval_size)]

    out = {"model": args.model, "eval_size": args.eval_size, "arms": {}}
    for arm in ("full_frame", "crop_global", "crop_local_mapped"):
        out["arms"][arm] = eval_arm(model, processor, samples, arm)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("MULTIREGION_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
