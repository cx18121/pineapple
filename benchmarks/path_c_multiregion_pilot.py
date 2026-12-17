from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from benchmarks.path_c_multiregion_eval import build_region_tool, cluster_dirty_regions
from benchmarks.path_c_pilot import make_ui_mutation_sample
from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_system_prompt,
    parse_xml_tool_call,
)


def build_multiregion_turn(
    sample: dict[str, Any],
    use_full_frame: bool,
    force_unchanged_target: bool = False,
) -> dict[str, Any]:
    """Build (messages, images, target_suffix, boxes, gt_px, gt_box, target_region)."""
    sys_prompt = build_system_prompt("tool", "browser") + (
        "\nWhen P-frame changed region crops are shown (Region 1, Region 2, ...), "
        "set region=<id> and emit coordinate=[x, y] in that crop's own [0..1000] scale "
        "(or region=0 for coordinates on the full turn-0 screen)."
    )
    img0 = Image.fromarray(sample["rgb0"])
    img1 = Image.fromarray(sample["rgb1"])
    boxes = cluster_dirty_regions(sample["dirty_coords"], 1280, 720, tile_size=32, halo=1, merge_gap=2, max_regions=3)

    if force_unchanged_target:
        # Target an unchanged left-sidebar Menu item (present on Turn-0 I-frame!) if sidebar exists and not overlapped by dirty box
        rng = random.Random(sample["seed"] + 777)
        menu_idx = rng.randint(1, 7)
        gt_x = 102
        gt_y = 74 + (menu_idx - 1) * 66 + 22
        overlaps = any(bx0 <= gt_x <= bx1 and by0 <= gt_y <= by1 for bx0, by0, bx1, by1 in boxes)
        if not overlaps:
            instr = f"Click 'Menu {menu_idx}' in the left sidebar."
            gt_box = (14, 74 + (menu_idx - 1) * 66, 190, 74 + (menu_idx - 1) * 66 + 44)
            target_reg = 0
            local_nx = int(round(gt_x * 1000.0 / 1280.0))
            local_ny = int(round(gt_y * 1000.0 / 720.0))
        else:
            force_unchanged_target = False

    if not force_unchanged_target:
        instr = sample["instruction"]
        gt_x, gt_y = int(sample["gt_x"]), int(sample["gt_y"])
        bw, bh = (100, 17) if sample["archetype"] == "dropdown_option" else (65, 22)
        gt_box = (gt_x - bw, gt_y - bh, gt_x + bw, gt_y + bh)
        if use_full_frame or not boxes:
            target_reg = 0
            local_nx = int(round(gt_x * 1000.0 / 1280.0))
            local_ny = int(round(gt_y * 1000.0 / 720.0))
        else:
            # Find which dirty region box contains (gt_x, gt_y)
            target_reg = 0
            for r_i, (bx0, by0, bx1, by1) in enumerate(boxes, start=1):
                if bx0 <= gt_x <= bx1 and by0 <= gt_y <= by1:
                    target_reg = r_i
                    local_nx = int(round((gt_x - bx0) * 1000.0 / max(1, bx1 - bx0)))
                    local_ny = int(round((gt_y - by0) * 1000.0 / max(1, by1 - by0)))
                    break
            if target_reg == 0:
                local_nx = int(round(gt_x * 1000.0 / 1280.0))
                local_ny = int(round(gt_y * 1000.0 / 720.0))

    if use_full_frame:
        images = [img0, img1]
        turn1_content: list[dict[str, Any]] = [
            {"type": "image"},
            {"type": "text", "text": "Current full screen (region=0). Emit the next computer_use call."},
        ]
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
        turn1_content.append({
            "type": "text",
            "text": "Emit computer_use with region=<1..N> and coordinate=[x, y] inside that region image's [0..1000] frame (or region=0 for the full turn-0 screen).",
        })

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {instr}"}]},
        {
            "role": "assistant",
            "content": "<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n</function>\n</tool_call>",
        },
        {"role": "tool", "name": "computer_use", "content": "Dispatched wait."},
        {"role": "user", "content": turn1_content},
    ]
    target_suffix = (
        f"\nleft_click\n</parameter>\n<parameter=region>\n{target_reg}"
        f"\n</parameter>\n<parameter=coordinate>\n[{local_nx}, {local_ny}]"
        "\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    return {
        "messages": messages,
        "images": images,
        "target_suffix": target_suffix,
        "boxes": boxes,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_box": gt_box,
        "target_reg": target_reg,
        "archetype": "unchanged_iframe" if force_unchanged_target else sample["archetype"],
    }


@torch.inference_mode()
def precompute_crop_example(
    model: Qwen3_5ForConditionalGeneration,
    processor: Any,
    tools: list[dict[str, Any]],
    item: dict[str, Any],
    for_train: bool,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    image_token_id = int(model.config.image_token_id)
    embed_tokens = model.get_input_embeddings()

    prompt_str = processor.apply_chat_template(
        item["messages"],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ) + XML_TOOL_PREFILL
    full_str = prompt_str + item["target_suffix"] if for_train else prompt_str
    proc = processor(text=[full_str], images=item["images"], return_tensors="pt")
    input_ids = proc["input_ids"].to(device)
    pixel_values = proc["pixel_values"].to(device)
    image_grid_thw = proc["image_grid_thw"].to(device)
    mm_token_type_ids = proc["mm_token_type_ids"].to(device)

    pos_3d, _ = model.model.get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
    )
    vis_out = model.model.get_image_features(pixel_values, image_grid_thw)
    img_embeds = torch.cat(vis_out.pooler_output, dim=0)
    merge = int(model.config.vision_config.spatial_merge_size)
    p_toks = int((image_grid_thw[1:].prod(dim=-1) // (merge * merge)).sum().item()) if image_grid_thw.shape[0] > 1 else 0

    embeds = embed_tokens(input_ids).clone()
    img_mask = input_ids[0] == image_token_id
    embeds[0, img_mask] = img_embeds.to(embeds.dtype)

    if for_train:
        p_ids = processor(text=[prompt_str], images=item["images"], return_tensors="pt")["input_ids"]
        prompt_len = int(p_ids.shape[1])
        assert input_ids[0, :prompt_len].cpu().tolist() == p_ids[0].tolist()
    else:
        prompt_len = int(input_ids.shape[1])

    return {
        "input_ids": input_ids[0].cpu(),
        "embeds": embeds[0].cpu(),
        "pos_3d": pos_3d[:, 0, :].cpu(),
        "prompt_len": prompt_len,
        "p_tokens": p_toks,
        "boxes": item["boxes"],
        "gt_x": item["gt_x"],
        "gt_y": item["gt_y"],
        "gt_box": item["gt_box"],
        "target_reg": item["target_reg"],
        "archetype": item["archetype"],
    }


@torch.inference_mode()
def greedy_decode(model: Any, tokenizer: Any, embeds: torch.Tensor, pos_3d: torch.Tensor, max_new: int = 44) -> str:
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

    for _ in range(max_new - 1):
        if next_tok in eos_ids:
            break
        tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        max_pos += 1
        step_pos_3d = torch.full((3, 1, 1), max_pos, device=device, dtype=torch.long)
        step_text_pos = torch.tensor([[[cur_text_pos]]], device=device, dtype=torch.long)
        cur_text_pos += 1
        out = model(
            input_ids=tok_t,
            position_ids=torch.cat([step_text_pos, step_pos_3d], dim=0),
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        txt = tokenizer.decode(generated, skip_special_tokens=False)
        if "</tool_call>" in txt or "</function>" in txt:
            break
    return XML_TOOL_PREFILL + tokenizer.decode(generated, skip_special_tokens=False)


@torch.inference_mode()
def evaluate_set(model: Any, tokenizer: Any, cache_list: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    errs: list[float] = []
    box_hits = 0
    reg_hits = 0
    by_arch: dict[str, list[tuple[float, bool]]] = {}
    p_toks: list[int] = []

    for ex in cache_list:
        embeds = ex["embeds"].unsqueeze(0).to(device)
        pos_3d = ex["pos_3d"].unsqueeze(1).to(device)
        p_toks.append(ex["p_tokens"])
        full_xml = greedy_decode(model, tokenizer, embeds, pos_3d)
        xml_args = parse_xml_tool_call(full_xml)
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
                boxes = ex["boxes"]
                if 1 <= reg_used <= len(boxes):
                    bx0, by0, bx1, by1 = boxes[reg_used - 1]
                    pred_x = int(round(bx0 + (lx / 1000.0) * (bx1 - bx0)))
                    pred_y = int(round(by0 + (ly / 1000.0) * (by1 - by0)))
                else:
                    pred_x = int(round(lx * 1280.0 / 1000.0))
                    pred_y = int(round(ly * 720.0 / 1000.0))
        if reg_used == ex["target_reg"]:
            reg_hits += 1
        if pred_x is not None and pred_y is not None:
            err = math.hypot(pred_x - ex["gt_x"], pred_y - ex["gt_y"])
            gx0, gy0, gx1, gy1 = ex["gt_box"]
            hit = gx0 <= pred_x <= gx1 and gy0 <= pred_y <= gy1
        else:
            err = 999.0
            hit = False
        if hit:
            box_hits += 1
        errs.append(err)
        by_arch.setdefault(ex["archetype"], []).append((err, hit))

    valid_errs = [e for e in errs if e < 999.0]
    arch_stats = {
        k: {
            "n": len(v),
            "p50_px": round(statistics.median(e for e, _ in v), 1),
            "box_hit_pct": round(100.0 * sum(1 for _, h in v if h) / len(v), 1),
        }
        for k, v in sorted(by_arch.items())
    }
    res = {
        "tag": tag,
        "n": len(cache_list),
        "p_tokens_mean": round(statistics.mean(p_toks), 1),
        "err_p50_px": round(statistics.median(valid_errs), 1) if valid_errs else 999.0,
        "err_mean_px": round(statistics.mean(valid_errs), 1) if valid_errs else 999.0,
        "pct_within_5px": round(100.0 * sum(1 for e in valid_errs if e <= 5.0) / len(cache_list), 1),
        "pct_within_10px": round(100.0 * sum(1 for e in valid_errs if e <= 10.0) / len(cache_list), 1),
        "box_hit_pct": round(100.0 * box_hits / len(cache_list), 1),
        "reg_acc_pct": round(100.0 * reg_hits / len(cache_list), 1),
        "by_arch": arch_stats,
    }
    print(f"EVAL[{tag}]: {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--train-size", type=int, default=240)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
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
    assert "fla" not in sys.modules, "Refusing to train with fla loaded (fla#2074)"
    print(f"MODEL_LOADED load_s={time.perf_counter()-t0:.1f} gb={torch.cuda.memory_allocated()/(1024**3):.2f}", flush=True)

    tools = [build_region_tool()]
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]

    # Exact same 32 held-out screens + 8 unchanged-I-frame screens to test region=0 routing!
    eval_raw = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(args.eval_size)]
    eval_p_items = [build_multiregion_turn(s, use_full_frame=False, force_unchanged_target=False) for s in eval_raw]
    eval_full_items = [build_multiregion_turn(s, use_full_frame=True, force_unchanged_target=False) for s in eval_raw]
    eval_r0_items = [build_multiregion_turn(eval_raw[i], use_full_frame=False, force_unchanged_target=True) for i in range(8)]

    # Train mix: 65% crop P-frames, 20% full I-frames, 15% unchanged-I-frame target on P-frame (region=0)
    train_items: list[dict[str, Any]] = []
    for i in range(args.train_size):
        s = make_ui_mutation_sample(20_000 + i, quadrant_hint=quads[i % len(quads)])
        mod = i % 20
        if mod < 4:
            train_items.append(build_multiregion_turn(s, use_full_frame=True, force_unchanged_target=False))
        elif mod < 7:
            train_items.append(build_multiregion_turn(s, use_full_frame=False, force_unchanged_target=True))
        else:
            train_items.append(build_multiregion_turn(s, use_full_frame=False, force_unchanged_target=False))

    tc0 = time.perf_counter()
    eval_p_cache = [precompute_crop_example(base_model, processor, tools, x, for_train=False) for x in eval_p_items]
    eval_full_cache = [precompute_crop_example(base_model, processor, tools, x, for_train=False) for x in eval_full_items]
    eval_r0_cache = [precompute_crop_example(base_model, processor, tools, x, for_train=False) for x in eval_r0_items]
    train_cache = [precompute_crop_example(base_model, processor, tools, x, for_train=True) for x in train_items]
    print(f"CACHE_READY total_s={time.perf_counter()-tc0:.1f} train={len(train_cache)}", flush=True)

    before_p = evaluate_set(base_model, processor.tokenizer, eval_p_cache, tag="before_pframe")
    before_full = evaluate_set(base_model, processor.tokenizer, eval_full_cache, tag="before_full")
    before_r0 = evaluate_set(base_model, processor.tokenizer, eval_r0_cache, tag="before_region0")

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

    total_opt_steps = max(1, (len(train_cache) * args.epochs) // args.grad_accum)
    warmup_steps = max(4, total_opt_steps // 10)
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
        ep_loss = 0.0
        ep_n = 0
        for idx in order:
            ex = train_cache[idx]
            embeds = ex["embeds"].unsqueeze(0).to(device).requires_grad_(True)
            pos_3d = ex["pos_3d"].unsqueeze(1).to(device)
            ids_t = ex["input_ids"].unsqueeze(0).to(device)
            prompt_len = ex["prompt_len"]
            text_1d = torch.arange(embeds.shape[1], device=device, dtype=torch.long).view(1, 1, -1)
            pos_4d = torch.cat([text_1d, pos_3d], dim=0)

            out = model.base_model.model.model(inputs_embeds=embeds, position_ids=pos_4d, use_cache=False)
            h_sup = out.last_hidden_state[0, prompt_len - 1 : -1, :]
            target_y = ids_t[0, prompt_len:]
            logits = F.linear(h_sup, lm_head_w).float()
            loss = F.cross_entropy(logits, target_y) / float(args.grad_accum)
            loss.backward()

            ep_loss += float(loss.item() * args.grad_accum)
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
                        "loss": round(ep_loss / ep_n, 4),
                        "lr": round(cur_lr, 7),
                        "elapsed_s": round(time.perf_counter() - t_train, 1),
                        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
                    }
                    train_log.append(row)
                    print("TRAIN_STEP:", json.dumps(row), flush=True)

        ep_p = evaluate_set(model, processor.tokenizer, eval_p_cache, tag=f"ep{ep+1}_pframe")
        ep_full = evaluate_set(model, processor.tokenizer, eval_full_cache, tag=f"ep{ep+1}_full")
        ep_r0 = evaluate_set(model, processor.tokenizer, eval_r0_cache, tag=f"ep{ep+1}_region0")
        train_log.append({"epoch_eval": ep + 1, "pframe": ep_p, "full": ep_full, "region0": ep_r0})
        model.train()

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    print(f"ADAPTER_SAVED {args.adapter_dir}", flush=True)

    summary = {
        "model": args.model,
        "train_size": args.train_size,
        "epochs": args.epochs,
        "train_wall_s": round(time.perf_counter() - t_train, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        "before": {"pframe": before_p, "full": before_full, "region0": before_r0},
        "final": {"pframe": ep_p, "full": ep_full, "region0": ep_r0},
        "train_log": train_log,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("MULTIREGION_PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
