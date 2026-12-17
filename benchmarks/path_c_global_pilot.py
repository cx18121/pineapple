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

from benchmarks.path_c_pilot import make_ui_mutation_sample
from benchmarks.path_c_train_prod import (
    build_real_trajectory_examples,
    format_xml_calls_after_prefill,
    make_real_bg_mutation,
    precompute_example,
    render_engine_prompt,
)
from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_computer_use_tool,
    build_system_prompt,
    parse_action_args,
    parse_all_xml_tool_calls,
    parse_xml_tool_call,
)
from pineapple.pframe import build_pframe_regions, should_send_pframe


def build_global_sys_prompt() -> str:
    return (
        build_system_prompt("tool", "browser", pframe_mode="off")
        + "\nWhen changed region crops R1[x0,y0,x1,y1]..RN are shown instead of a full screen, "
        "always emit global full-screen coordinate=[x, y] in 0..1000 using each region's [x0,y0,x1,y1] bounds."
    )


def build_global_synth_item(
    sample: dict[str, Any],
    sys_prompt: str,
    *,
    use_full_frame: bool,
    force_unchanged_target: bool = False,
) -> dict[str, Any]:
    rgb0, rgb1 = sample["rgb0"], sample["rgb1"]
    h, w, _ = rgb1.shape
    regs, _ = build_pframe_regions(rgb0, rgb1)

    if force_unchanged_target:
        rng = random.Random(sample["seed"] + 777)
        menu_idx = rng.randint(1, 7)
        gt_x, gt_y = 102, 74 + (menu_idx - 1) * 66 + 22
        if not any(rb.contains_px(gt_x, gt_y) for rb in regs):
            instr = f"Click 'Menu {menu_idx}' in the left sidebar."
            gt_box = (14, 74 + (menu_idx - 1) * 66, 190, 74 + (menu_idx - 1) * 66 + 44)
        else:
            force_unchanged_target = False

    if not force_unchanged_target:
        instr = sample["instruction"]
        gt_x, gt_y = int(sample["gt_x"]), int(sample["gt_y"])
        bw, bh = (100, 17) if sample["archetype"] == "dropdown_option" else (65, 22)
        gt_box = (gt_x - bw, gt_y - bh, gt_x + bw, gt_y + bh)

    img0, img1 = Image.fromarray(rgb0), Image.fromarray(rgb1)
    if use_full_frame or not regs:
        images = [img0, img1]
        turn1_content: list[dict[str, Any]] = [
            {"type": "image"},
            {"type": "text", "text": "Current screen. Emit the next computer_use call."},
        ]
    else:
        images = [img0, *[rb.crop_from(rgb1) for rb in regs]]
        turn1_content = []
        for rb in regs:
            turn1_content.append({"type": "text", "text": rb.tag()})
            turn1_content.append({"type": "image"})
        turn1_content.append({"type": "text", "text": "Current screen. Emit the next computer_use call."})

    # ALWAYS global [gx, gy] in 0..1000! Zero region prefix, zero coordinate-frame aliasing!
    gx = max(0, min(1000, int(round(gt_x * 1000.0 / w))))
    gy = max(0, min(1000, int(round(gt_y * 1000.0 / h))))
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {instr}"}]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_0_0", "type": "function", "function": {"name": "computer_use", "arguments": {"action": "wait"}}}],
        },
        {"role": "tool", "tool_call_id": "call_0_0", "name": "computer_use", "content": "Dispatched wait."},
        {"role": "user", "content": turn1_content},
    ]
    target_suffix = format_xml_calls_after_prefill([{"action": "left_click", "coordinate": [gx, gy]}])
    return {
        "messages": messages,
        "images": images,
        "target_suffix": target_suffix,
        "use_xml_jump": True,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_box": gt_box,
        "archetype": "unchanged_iframe" if force_unchanged_target else sample["archetype"],
        "source": "global_synth",
    }


@torch.inference_mode()
def greedy_decode(model: Any, tokenizer: Any, embeds: torch.Tensor, pos_3d: torch.Tensor, max_new: int = 40) -> str:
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
def evaluate_global_set(model: Any, tokenizer: Any, cache_list: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    errs: list[float] = []
    box_hits = 0
    by_arch: dict[str, list[tuple[float, bool]]] = {}
    p_toks: list[int] = []

    for idx, ex in enumerate(cache_list):
        embeds = ex["embeds"].unsqueeze(0).to(device)
        pos_3d = ex["pos_3d"].unsqueeze(1).to(device)
        p_toks.append(ex["p_tokens"])
        full_xml = greedy_decode(model, tokenizer, embeds, pos_3d)
        xml_args = parse_xml_tool_call(full_xml)
        parsed = parse_action_args(xml_args, 1280, 720, idx) if xml_args else None
        if parsed is not None and parsed.action == "left_click":
            err = math.hypot(parsed.x - ex["gt_x"], parsed.y - ex["gt_y"])
            gx0, gy0, gx1, gy1 = ex["gt_box"]
            hit = gx0 <= parsed.x <= gx1 and gy0 <= parsed.y <= gy1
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
        "by_arch": arch_stats,
    }
    print(f"EVAL[{tag}]: {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--trajs-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=280)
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
    print(f"GLOBAL_MODEL_LOADED load_s={time.perf_counter()-t0:.1f}", flush=True)

    sys_prompt = build_global_sys_prompt()
    tools = [build_computer_use_tool("browser")]
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]

    # Load real webpage backgrounds for realbg train & eval
    _, real_rgbs = build_real_trajectory_examples(args.trajs_dir, sys_prompt, max_window_steps=4)

    raw_train: list[dict[str, Any]] = []
    # 180 synthetic 4-quadrant + 100 real-webpage background mutations (all global [gx, gy]!)
    for i in range(180):
        s = make_ui_mutation_sample(40_000 + i, quadrant_hint=quads[i % len(quads)])
        mod = i % 10
        if mod < 2:
            raw_train.append(build_global_synth_item(s, sys_prompt, use_full_frame=True))
        elif mod < 4:
            raw_train.append(build_global_synth_item(s, sys_prompt, use_full_frame=False, force_unchanged_target=True))
        else:
            raw_train.append(build_global_synth_item(s, sys_prompt, use_full_frame=False))
    for i in range(100):
        bg = real_rgbs[i % len(real_rgbs)]
        s = make_real_bg_mutation(bg, 60_000 + i, quadrant_hint=quads[i % len(quads)])
        raw_train.append(build_global_synth_item(s, sys_prompt, use_full_frame=(i % 6 == 0)))

    # Held-out eval: exact same 32 unseen synthetic screens + 16 unseen real-webpage P-frames + 8 unchanged I-frame screens
    eval_synth_raw = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(32)]
    eval_p_items = [build_global_synth_item(s, sys_prompt, use_full_frame=False) for s in eval_synth_raw]
    eval_full_items = [build_global_synth_item(s, sys_prompt, use_full_frame=True) for s in eval_synth_raw]
    eval_r0_items = [build_global_synth_item(eval_synth_raw[i], sys_prompt, use_full_frame=False, force_unchanged_target=True) for i in range(8)]
    eval_realbg_items = [
        build_global_synth_item(
            make_real_bg_mutation(real_rgbs[(i * 3) % len(real_rgbs)], 200_000 + i, quadrant_hint=quads[i % len(quads)]),
            sys_prompt,
            use_full_frame=False,
        )
        for i in range(16)
    ]

    tc0 = time.perf_counter()
    train_cache = [e for item in raw_train if (e := precompute_example(base_model, processor, tools, item, for_train=True)) is not None]
    eval_p_cache = [e for item in eval_p_items if (e := precompute_example(base_model, processor, tools, item, for_train=False)) is not None]
    eval_full_cache = [e for item in eval_full_items if (e := precompute_example(base_model, processor, tools, item, for_train=False)) is not None]
    eval_r0_cache = [e for item in eval_r0_items if (e := precompute_example(base_model, processor, tools, item, for_train=False)) is not None]
    eval_realbg_cache = [e for item in eval_realbg_items if (e := precompute_example(base_model, processor, tools, item, for_train=False)) is not None]
    print(f"GLOBAL_CACHE_READY s={time.perf_counter()-tc0:.1f} train={len(train_cache)}", flush=True)

    before_eval = {
        "pframe": evaluate_global_set(base_model, processor.tokenizer, eval_p_cache, tag="before_pframe"),
        "realbg": evaluate_global_set(base_model, processor.tokenizer, eval_realbg_cache, tag="before_realbg"),
        "full": evaluate_global_set(base_model, processor.tokenizer, eval_full_cache, tag="before_full"),
        "region0": evaluate_global_set(base_model, processor.tokenizer, eval_r0_cache, tag="before_region0"),
    }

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
                if opt_step % 15 == 0 or opt_step == 1:
                    row = {
                        "epoch": ep + 1,
                        "opt_step": opt_step,
                        "total_steps": total_opt_steps,
                        "loss": round(ep_loss / ep_n, 4),
                        "lr": round(cur_lr, 7),
                        "elapsed_s": round(time.perf_counter() - t_train, 1),
                    }
                    train_log.append(row)
                    print("GLOBAL_STEP:", json.dumps(row), flush=True)

        ep_eval = {
            "pframe": evaluate_global_set(model, processor.tokenizer, eval_p_cache, tag=f"ep{ep+1}_pframe"),
            "realbg": evaluate_global_set(model, processor.tokenizer, eval_realbg_cache, tag=f"ep{ep+1}_realbg"),
            "full": evaluate_global_set(model, processor.tokenizer, eval_full_cache, tag=f"ep{ep+1}_full"),
            "region0": evaluate_global_set(model, processor.tokenizer, eval_r0_cache, tag=f"ep{ep+1}_region0"),
        }
        train_log.append({"epoch_eval": ep + 1, "eval": ep_eval})
        model.train()

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    summary = {
        "model": args.model,
        "train_examples": len(train_cache),
        "epochs": args.epochs,
        "train_wall_s": round(time.perf_counter() - t_train, 1),
        "before": before_eval,
        "final": ep_eval,
        "train_log": train_log,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("GLOBAL_PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
