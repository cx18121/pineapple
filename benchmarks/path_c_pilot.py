from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_computer_use_tool,
    build_system_prompt,
    parse_action_args,
    parse_xml_tool_call,
)
from pineapple.protocol import compute_dirty_tiles


ACTION_LABELS = [
    "CONFIRM NOW", "SAVE CHANGES", "DELETE ITEM", "SUBMIT FORM",
    "APPLY FILTER", "CONTINUE", "APPROVE", "DEPLOY NOW",
    "RETRY JOB", "CHECKOUT", "ARCHIVE", "EXPORT CSV",
]
DROPDOWN_OPTIONS = [
    "In Progress", "High Priority", "Past Year", "Price (high to low)",
    "Most commented", "Done", "Backlog", "Newest first",
]
BUTTON_COLORS = [
    ((220, 38, 38), (153, 27, 27)),
    ((37, 99, 235), (29, 78, 216)),
    ((22, 163, 74), (21, 128, 61)),
    ((234, 88, 12), (194, 65, 12)),
    ((124, 58, 237), (91, 33, 182)),
    ((15, 23, 42), (30, 41, 59)),
]


def draw_base_canvas(rng: random.Random, width: int = 1280, height: int = 720) -> Image.Image:
    bg_tone = rng.randint(236, 250)
    base = Image.new("RGB", (width, height), (bg_tone, bg_tone + 2, min(255, bg_tone + 5)))
    d = ImageDraw.Draw(base)
    nav_c = rng.choice([(20, 28, 44), (31, 41, 55), (17, 24, 39), (30, 58, 138)])
    d.rectangle([0, 0, width, 52], fill=nav_c)
    d.text((20, 17), f"App Console #{rng.randint(10, 999)}", fill=(245, 248, 255))
    for i in range(5):
        x0 = 320 + i * 130
        d.rounded_rectangle([x0, 11, x0 + 104, 41], radius=6, fill=(55, 65, 81))
        d.text((x0 + 14, 19), f"Tab {i + 1}", fill=(229, 231, 235))

    has_sidebar = rng.random() < 0.75
    content_x0 = 225 if has_sidebar else 24
    if has_sidebar:
        d.rectangle([0, 52, 205, height], fill=(228, 233, 241))
        for r in range(8):
            y0 = 74 + r * 66
            d.rounded_rectangle([14, y0, 190, y0 + 44], radius=6, fill=(255, 255, 255), outline=(203, 213, 225))
            d.text((28, y0 + 15), f"Menu {r + 1}", fill=(51, 65, 85))

    # Draw cards or table rows for diverse visual landmarks
    if rng.random() < 0.55:
        cols = 3
        col_w = (width - content_x0 - 40) // cols
        for row in range(3):
            for col in range(cols):
                x0 = content_x0 + col * col_w
                y0 = 80 + row * 200
                d.rounded_rectangle([x0, y0, x0 + col_w - 22, y0 + 172], radius=10, fill=(255, 255, 255), outline=(209, 217, 230))
                d.rectangle([x0 + 14, y0 + 16, x0 + 130, y0 + 30], fill=(216, 223, 234))
                d.rectangle([x0 + 14, y0 + 44, x0 + col_w - 48, y0 + 56], fill=(235, 239, 246))
                d.rectangle([x0 + 14, y0 + 68, x0 + col_w - 80, y0 + 80], fill=(235, 239, 246))
                d.text((x0 + 14, y0 + 124), f"Item R{row + 1}C{col + 1}", fill=(100, 116, 139))
    else:
        for row in range(9):
            y0 = 78 + row * 68
            fill = (255, 255, 255) if row % 2 == 0 else (248, 250, 252)
            d.rectangle([content_x0, y0, width - 28, y0 + 56], fill=fill, outline=(218, 225, 235))
            d.text((content_x0 + 18, y0 + 20), f"ROW-{1000 + row * 17}  Status: Pending  Priority: Normal", fill=(51, 65, 85))
    return base


def make_ui_mutation_sample(
    seed: int,
    quadrant_hint: tuple[int, int] | None = None,
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    rng = random.Random(seed)
    base = draw_base_canvas(rng, width=width, height=height)
    p_img = base.copy()
    dp = ImageDraw.Draw(p_img)

    archetype = rng.choice(["modal_button", "dropdown_option", "multi_region", "inline_button"])
    if quadrant_hint is not None:
        qx, qy = quadrant_hint
        cx = rng.randint(max(95, qx - 90), min(width - 95, qx + 90))
        cy = rng.randint(max(90, qy - 60), min(height - 60, qy + 60))
    else:
        cx = rng.randint(95, width - 95)
        cy = rng.randint(95, height - 65)

    if archetype == "dropdown_option":
        opts = rng.sample(DROPDOWN_OPTIONS, 5)
        target_idx = rng.randrange(len(opts))
        target_lbl = opts[target_idx]
        menu_w = 200
        row_h = 34
        menu_h = row_h * len(opts) + 12
        x0 = max(10, min(width - menu_w - 10, cx - menu_w // 2))
        y0 = max(58, min(height - menu_h - 10, cy - target_idx * row_h - row_h // 2))
        dp.rounded_rectangle([x0, y0, x0 + menu_w, y0 + menu_h], radius=8, fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        for i, opt in enumerate(opts):
            ry0 = y0 + 6 + i * row_h
            if i == target_idx:
                dp.rectangle([x0 + 4, ry0, x0 + menu_w - 4, ry0 + row_h - 2], fill=(239, 246, 255))
            dp.text((x0 + 16, ry0 + 10), opt, fill=(15, 23, 42))
        gt_x = x0 + menu_w // 2
        gt_y = y0 + 6 + target_idx * row_h + row_h // 2
        instr = f"Click the '{target_lbl}' option in the dropdown menu that just opened."
    else:
        lbl = rng.choice(ACTION_LABELS)
        fill_c, border_c = rng.choice(BUTTON_COLORS)
        bw = rng.randint(118, 176)
        bh = rng.randint(38, 52)
        x0 = max(16, min(width - bw - 16, cx - bw // 2))
        y0 = max(84, min(height - bh - 16, cy - bh // 2))
        x1, y1 = x0 + bw, y0 + bh
        if archetype in ("modal_button", "multi_region"):
            dp.rounded_rectangle(
                [max(4, x0 - 16), max(56, y0 - 30), min(width - 4, x1 + 16), min(height - 4, y1 + 14)],
                radius=8,
                fill=(255, 255, 255),
                outline=(71, 85, 105),
                width=2,
            )
            dp.text((x0 - 4, max(60, y0 - 22)), "Updated Panel", fill=(30, 41, 59))
        dp.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=fill_c, outline=border_c, width=2)
        dp.text((x0 + 14, y0 + (bh - 12) // 2), lbl, fill=(255, 255, 255))
        if archetype == "multi_region":
            # Add a second unrelated dirty banner in the opposite corner (tests multi-region P-frames!)
            tx0 = 24 if x0 > width // 2 else width - 250
            ty0 = height - 68 if y0 < height // 2 else 64
            dp.rounded_rectangle([tx0, ty0, tx0 + 220, ty0 + 44], radius=6, fill=(254, 243, 199), outline=(217, 119, 6), width=2)
            dp.text((tx0 + 14, ty0 + 15), "Sync complete (2 items)", fill=(146, 64, 14))
        gt_x = (x0 + x1) // 2
        gt_y = (y0 + y1) // 2
        instr = f"Click the '{lbl}' button that just appeared on screen."

    rgb0 = np.asarray(base)
    rgb1 = np.asarray(p_img)
    dirty_coords, _, dirty_ratio = compute_dirty_tiles(rgb0, rgb1, tile_size=32)
    return {
        "seed": seed,
        "archetype": archetype,
        "rgb0": rgb0,
        "rgb1": rgb1,
        "gt_x": int(gt_x),
        "gt_y": int(gt_y),
        "norm_x": int(round(gt_x * 1000.0 / width)),
        "norm_y": int(round(gt_y * 1000.0 / height)),
        "instruction": instr,
        "dirty_coords": dirty_coords,
        "dirty_ratio": float(dirty_ratio),
    }


def expand_halo(coords: list[tuple[int, int]], grid_h: int, grid_w: int, halo: int) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for ty, tx in coords:
        for dy in range(-halo, halo + 1):
            ny = ty + dy
            if 0 <= ny < grid_h:
                for dx in range(-halo, halo + 1):
                    nx = tx + dx
                    if 0 <= nx < grid_w:
                        out.add((ny, nx))
    return out


def select_indices_with_run_pads(
    dirty_coords: list[tuple[int, int]],
    grid_h: int,
    grid_w: int,
    mode: str,
    rng: random.Random | None = None,
) -> tuple[list[int], list[int]]:
    total = grid_h * grid_w
    if mode == "full_frame":
        return list(range(total)), []
    if mode == "sparse_bare":
        kept = sorted({ty * grid_w + tx for ty, tx in dirty_coords if 0 <= ty < grid_h and 0 <= tx < grid_w})
        return kept, []
    if mode == "sparse_pos_pad":
        halo = 1
        kept_set = expand_halo(dirty_coords, grid_h, grid_w, halo=halo)
        kept_idx = {ty * grid_w + tx for ty, tx in kept_set}
        pad_idx: list[int] = []
        i = 0
        while i < total:
            if i in kept_idx:
                i += 1
                continue
            j = i
            while j < total and j not in kept_idx:
                j += 1
            pad_idx.append(j - 1)
            i = j
        return sorted(kept_idx | set(pad_idx)), pad_idx
    if mode == "train_stochastic":
        assert rng is not None
        r = rng.random()
        if r < 0.25:
            return list(range(total)), []
        halo = 1 if rng.random() < 0.80 else 0
        kept_set = expand_halo(dirty_coords, grid_h, grid_w, halo=halo)
        kept_idx = {ty * grid_w + tx for ty, tx in kept_set}
        # Optional stochastic extra unchanged tiles (0% to 15%) for sparsity robustness
        extra_rate = rng.uniform(0.0, 0.12)
        if extra_rate > 0:
            for idx in range(total):
                if idx not in kept_idx and rng.random() < extra_rate:
                    kept_idx.add(idx)
        pad_idx = []
        if rng.random() < 0.85:
            i = 0
            while i < total:
                if i in kept_idx:
                    i += 1
                    continue
                j = i
                while j < total and j not in kept_idx:
                    j += 1
                pad_idx.append(j - 1)
                i = j
        return sorted(kept_idx | set(pad_idx)), pad_idx
    raise ValueError(f"Unknown mode: {mode}")


def build_prompt_and_target(processor: Any, instr: str, norm_x: int, norm_y: int) -> tuple[str, str]:
    sys_prompt = build_system_prompt("tool", "browser")
    tools = [build_computer_use_tool("browser")]
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {instr}"}]},
        {
            "role": "assistant",
            "content": "<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n</function>\n</tool_call>",
        },
        {"role": "tool", "name": "computer_use", "content": "Dispatched wait."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Current screen. Emit the next computer_use call."}]},
    ]
    prompt_str = processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ) + XML_TOOL_PREFILL
    target_suffix = (
        f"\nleft_click\n</parameter>\n<parameter=coordinate>\n[{norm_x}, {norm_y}]"
        "\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    return prompt_str, target_suffix


@torch.inference_mode()
def precompute_example(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    collect_teacher_kl: bool,
    kl_topk: int = 32,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    image_token_id = int(model.config.image_token_id)
    embed_tokens = model.get_input_embeddings()

    prompt_str, target_suffix = build_prompt_and_target(
        processor, sample["instruction"], sample["norm_x"], sample["norm_y"]
    )
    full_str = prompt_str + target_suffix if collect_teacher_kl else prompt_str
    img0 = Image.fromarray(sample["rgb0"])
    img1 = Image.fromarray(sample["rgb1"])
    proc = processor(text=[full_str], images=[img0, img1], return_tensors="pt")
    input_ids = proc["input_ids"].to(device)
    pixel_values = proc["pixel_values"].to(device)
    image_grid_thw = proc["image_grid_thw"].to(device)
    mm_token_type_ids = proc["mm_token_type_ids"].to(device)

    pos_3d_dense, _ = model.model.get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
    )
    pos_3d_dense = pos_3d_dense.to(device)

    vis_out = model.model.get_image_features(pixel_values, image_grid_thw)
    img1_emb, img2_emb = vis_out.pooler_output[0], vis_out.pooler_output[1]
    merge = int(model.config.vision_config.spatial_merge_size)
    grid_h = int(image_grid_thw[1, 1].item()) // merge
    grid_w = int(image_grid_thw[1, 2].item()) // merge
    n_img = grid_h * grid_w

    dense_embeds = embed_tokens(input_ids).clone()
    img_positions = torch.nonzero(input_ids[0] == image_token_id, as_tuple=False).squeeze(-1)
    dense_embeds[0, img_positions[:n_img]] = img1_emb.to(dense_embeds.dtype)
    dense_embeds[0, img_positions[n_img:]] = img2_emb.to(dense_embeds.dtype)
    img2_start = int(img_positions[n_img].item())
    img2_end = img2_start + n_img

    # Find exact prompt length without BPE boundary assumptions
    if collect_teacher_kl:
        prompt_only_ids = processor(text=[prompt_str], images=[img0, img1], return_tensors="pt")["input_ids"]
        prompt_len = int(prompt_only_ids.shape[1])
        assert input_ids[0, :prompt_len].cpu().tolist() == prompt_only_ids[0].tolist(), "prompt token boundary mismatch"
        assert input_ids.shape[1] > prompt_len

        # Frozen full-frame teacher logits on the exact supervised target positions!
        text_1d = torch.arange(input_ids.shape[1], device=device, dtype=torch.long).view(1, 1, -1)
        pos_4d = torch.cat([text_1d, pos_3d_dense], dim=0)
        out = model.model(inputs_embeds=dense_embeds, position_ids=pos_4d, use_cache=False)
        # Predict position prompt_len..L-1 from hidden positions prompt_len-1..L-2
        h_sup = out.last_hidden_state[0, prompt_len - 1 : -1, :]
        t_logits = F.linear(h_sup, model.lm_head.weight).float()
        t_log_probs = F.log_softmax(t_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(t_log_probs, k=kl_topk, dim=-1)
        teacher_top_idx = topk_idx.to(torch.int32).cpu()
        teacher_top_lp = topk_vals.to(torch.float16).cpu()
    else:
        prompt_len = int(input_ids.shape[1])
        teacher_top_idx = None
        teacher_top_lp = None

    return {
        "input_ids": input_ids[0].cpu(),
        "dense_embeds": dense_embeds[0].cpu(),
        "pos_3d_dense": pos_3d_dense[:, 0, :].cpu(),
        "img1_emb": img1_emb.cpu(),
        "img2_start": img2_start,
        "img2_end": img2_end,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "prompt_len": prompt_len,
        "dirty_coords": sample["dirty_coords"],
        "dirty_ratio": sample["dirty_ratio"],
        "gt_x": sample["gt_x"],
        "gt_y": sample["gt_y"],
        "archetype": sample["archetype"],
        "teacher_top_idx": teacher_top_idx,
        "teacher_top_lp": teacher_top_lp,
    }


def slice_cached_example(
    ex: dict[str, Any],
    mode: str,
    device: torch.device,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    kept_local, pad_local = select_indices_with_run_pads(
        ex["dirty_coords"], ex["grid_h"], ex["grid_w"], mode=mode, rng=rng
    )
    img2_start = ex["img2_start"]
    img2_end = ex["img2_end"]
    seq_len = int(ex["input_ids"].shape[0])
    prefix_idx = list(range(0, img2_start))
    img2_idx = [img2_start + k for k in kept_local]
    suffix_idx = list(range(img2_end, seq_len))
    keep_t = torch.tensor(prefix_idx + img2_idx + suffix_idx, dtype=torch.long)

    embeds = ex["dense_embeds"][keep_t].clone()
    if pad_local:
        local_to_pos = {k: len(prefix_idx) + i for i, k in enumerate(kept_local)}
        img1_emb = ex["img1_emb"]
        for pk in pad_local:
            embeds[local_to_pos[pk]] = img1_emb[pk].to(embeds.dtype)

    pos_3d = ex["pos_3d_dense"][:, keep_t]
    ids_kept = ex["input_ids"][keep_t]
    n_dropped = (img2_end - img2_start) - len(kept_local)
    new_prompt_len = ex["prompt_len"] - n_dropped
    return (
        embeds.unsqueeze(0).to(device),
        pos_3d.unsqueeze(1).to(device),
        ids_kept.unsqueeze(0).to(device),
        new_prompt_len,
        len(kept_local),
    )


@torch.inference_mode()
def greedy_decode_cached(
    model: Any,
    tokenizer: Any,
    embeds: torch.Tensor,
    pos_3d: torch.Tensor,
    max_new_tokens: int = 36,
) -> str:
    device = embeds.device
    seq_len = embeds.shape[1]
    text_pos = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1)
    pos_4d = torch.cat([text_pos, pos_3d], dim=0)

    out = model(inputs_embeds=embeds, position_ids=pos_4d, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
    generated = [next_tok]
    max_pos = int(pos_3d.max().item())
    cur_text_pos = seq_len

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        max_pos += 1
        step_pos_3d = torch.full((3, 1, 1), max_pos, device=device, dtype=torch.long)
        step_text_pos = torch.tensor([[[cur_text_pos]]], device=device, dtype=torch.long)
        step_pos_4d = torch.cat([step_text_pos, step_pos_3d], dim=0)
        cur_text_pos += 1
        out = model(input_ids=tok_t, position_ids=step_pos_4d, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        txt = tokenizer.decode(generated, skip_special_tokens=False)
        if "</tool_call>" in txt or "</function>" in txt:
            break
    return tokenizer.decode(generated, skip_special_tokens=False)


@torch.inference_mode()
def evaluate_cached_set(
    model: Any,
    tokenizer: Any,
    eval_cache: list[dict[str, Any]],
    modes: list[str],
    tag: str,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    out_summary: dict[str, Any] = {}
    for mode in modes:
        errs: list[float] = []
        left_dx: list[float] = []
        right_dx: list[float] = []
        dy_list: list[float] = []
        p_toks: list[int] = []
        valid = 0
        for idx, ex in enumerate(eval_cache):
            embeds, pos_3d, _, _, n_p = slice_cached_example(ex, mode, device=device)
            p_toks.append(n_p)
            raw_gen = greedy_decode_cached(model, tokenizer, embeds, pos_3d)
            xml_args = parse_xml_tool_call(XML_TOOL_PREFILL + raw_gen)
            parsed = parse_action_args(xml_args, 1280, 720, idx) if xml_args else None
            if parsed is not None and parsed.action == "left_click":
                valid += 1
                dx = float(parsed.x - ex["gt_x"])
                dy = float(parsed.y - ex["gt_y"])
                errs.append(math.hypot(dx, dy))
                dy_list.append(dy)
                if ex["gt_x"] >= 640:
                    right_dx.append(dx)
                else:
                    left_dx.append(dx)
            else:
                errs.append(999.0)
        valid_errs = [e for e in errs if e < 999.0]
        row = {
            "valid": valid,
            "total": len(eval_cache),
            "p_tokens_mean": round(statistics.mean(p_toks), 1),
            "err_p50_px": round(statistics.median(valid_errs), 1) if valid_errs else 999.0,
            "err_mean_px": round(statistics.mean(valid_errs), 1) if valid_errs else 999.0,
            "left_dx_mean": round(statistics.mean(left_dx), 1) if left_dx else 999.0,
            "right_dx_mean": round(statistics.mean(right_dx), 1) if right_dx else 999.0,
            "dy_mean": round(statistics.mean(dy_list), 1) if dy_list else 999.0,
            "pct_within_10px": round(100.0 * sum(1 for e in valid_errs if e <= 10.0) / len(eval_cache), 1),
            "pct_within_30px": round(100.0 * sum(1 for e in valid_errs if e <= 30.0) / len(eval_cache), 1),
        }
        out_summary[mode] = row
        print(f"EVAL[{tag}] {mode:16s}: {json.dumps(row)}", flush=True)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--train-size", type=int, default=320)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--kl-weight", type=float, default=0.7)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    base_model.eval()
    assert "fla" not in sys.modules, "Refusing to train with fla loaded (fla#2074 SM120 backward divergence)"
    print(f"PILOT_MODEL_LOADED load_s={time.perf_counter()-t0:.1f} gb={torch.cuda.memory_allocated()/(1024**3):.2f}", flush=True)

    # Build held-out eval set (32 samples spanning 4x4 grid x 2) and train set (320 samples, completely disjoint seeds)
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]
    eval_samples = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(args.eval_size)]
    train_samples = [make_ui_mutation_sample(1_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(args.train_size)]

    tc0 = time.perf_counter()
    eval_cache = [precompute_example(base_model, processor, s, collect_teacher_kl=False) for s in eval_samples]
    train_cache = []
    for i, s in enumerate(train_samples):
        train_cache.append(precompute_example(base_model, processor, s, collect_teacher_kl=True, kl_topk=32))
        if (i + 1) % 80 == 0:
            print(f"PRECOMPUTED_TEACHER {i+1}/{args.train_size} ({time.perf_counter()-tc0:.1f}s)", flush=True)
    print(f"CACHE_READY total_s={time.perf_counter()-tc0:.1f}", flush=True)

    eval_modes = ["full_frame", "sparse_pos_pad", "sparse_bare"]
    before_eval = evaluate_cached_set(base_model, processor.tokenizer, eval_cache, eval_modes, tag="before")

    # Attach research-hardened LoRA: Attention + MLP + GDN(qkv, z, out_proj); freeze ViT, conv1d, in_proj_a/b
    for p in base_model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        exclude_modules=r".*visual.*",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"LORA_READY trainable_params={sum(p.numel() for p in trainable):,}", flush=True)

    total_opt_steps = max(1, (args.train_size * args.epochs) // args.grad_accum)
    warmup_steps = max(5, total_opt_steps // 10)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    device = next(model.parameters()).device
    lm_head_w = model.base_model.model.lm_head.weight
    rng = random.Random(2026)
    opt_step = 0
    micro_step = 0
    train_log: list[dict[str, Any]] = []
    t_train = time.perf_counter()

    model.train()
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        order = list(range(len(train_cache)))
        rng.shuffle(order)
        ep_sft = 0.0
        ep_kl = 0.0
        ep_n = 0
        for idx in order:
            ex = train_cache[idx]
            embeds, pos_3d, ids_kept, prompt_len, _ = slice_cached_example(
                ex, mode="train_stochastic", device=device, rng=rng
            )
            embeds = embeds.requires_grad_(True)
            text_1d = torch.arange(embeds.shape[1], device=device, dtype=torch.long).view(1, 1, -1)
            pos_4d = torch.cat([text_1d, pos_3d], dim=0)

            out = model.base_model.model.model(inputs_embeds=embeds, position_ids=pos_4d, use_cache=False)
            h_sup = out.last_hidden_state[0, prompt_len - 1 : -1, :]
            target_y = ids_kept[0, prompt_len:]
            logits = F.linear(h_sup, lm_head_w).float()
            sft_loss = F.cross_entropy(logits, target_y)

            # Frozen full-frame teacher KL on top-32 logits
            t_idx = ex["teacher_top_idx"].to(device=device, dtype=torch.long)
            t_lp = ex["teacher_top_lp"].to(device=device, dtype=torch.float32)
            t_probs = F.softmax(t_lp, dim=-1)
            s_log_probs_full = F.log_softmax(logits, dim=-1)
            s_lp_topk = torch.gather(s_log_probs_full, dim=-1, index=t_idx)
            # KL(p_teacher || p_student) on teacher top-32 support
            kl_loss = (t_probs * (torch.log(t_probs.clamp_min(1e-8)) - s_lp_topk)).sum(dim=-1).mean()

            loss = ((1.0 - args.kl_weight) * sft_loss + args.kl_weight * kl_loss) / float(args.grad_accum)
            loss.backward()

            ep_sft += float(sft_loss.item())
            ep_kl += float(kl_loss.item())
            ep_n += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                cur_lr = args.lr * lr_scale(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 10 == 0 or opt_step == 1:
                    row = {
                        "epoch": ep + 1,
                        "opt_step": opt_step,
                        "sft": round(ep_sft / ep_n, 4),
                        "kl": round(ep_kl / ep_n, 4),
                        "lr": round(cur_lr, 7),
                        "elapsed_s": round(time.perf_counter() - t_train, 1),
                        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
                    }
                    train_log.append(row)
                    print("TRAIN_STEP:", json.dumps(row), flush=True)

        # Epoch checkpoint eval
        ep_eval = evaluate_cached_set(model, processor.tokenizer, eval_cache, eval_modes, tag=f"ep{ep+1}")
        train_log.append({"epoch_eval": ep + 1, "eval": ep_eval})
        model.train()

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    print(f"ADAPTER_SAVED {args.adapter_dir}", flush=True)

    final_eval = evaluate_cached_set(model, processor.tokenizer, eval_cache, eval_modes, tag="final")
    summary = {
        "model": args.model,
        "train_size": args.train_size,
        "eval_size": args.eval_size,
        "epochs": args.epochs,
        "kl_weight": args.kl_weight,
        "lora_r": args.lora_r,
        "train_wall_s": round(time.perf_counter() - t_train, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        "before_eval": before_eval,
        "final_eval": final_eval,
        "train_log": train_log,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("PILOT_FINAL_SUMMARY:", json.dumps({"before": before_eval, "final": final_eval, "train_wall_s": summary["train_wall_s"], "peak_gb": summary["peak_gb"]}), flush=True)
    print("PATH_C_PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
