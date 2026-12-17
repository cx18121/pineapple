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

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from benchmarks.path_c_pilot import make_ui_mutation_sample
from benchmarks.path_c_train_prod import make_real_bg_mutation, rewrite_call_for_regions
from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_system_prompt,
    format_compact_call,
    parse_all_xml_tool_calls,
    parse_compact_action,
)
from pineapple.pframe import (
    RegionBox,
    build_pframe_regions,
    encode_global_to_region_coord,
    should_send_pframe,
)


def render_compact_prompt(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    use_thinking: bool,
) -> str:
    """Exact byte-for-byte mirror of InProcVLLMBackend._render_prompt in compact mode."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": "low",
    }
    try:
        rendered = str(processor.apply_chat_template(messages, **kwargs))
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        rendered = str(processor.apply_chat_template(messages, **kwargs))
    if not use_thinking and not rendered.rstrip().endswith("</think>"):
        rendered = f"{rendered}\n</think>\n"
    return rendered


def build_compact_real_examples(
    trajs_root: Path,
    sys_prompt: str,
    max_window_steps: int = 7,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Convert all 16 real multi-turn browser trajectories into Unified Compact S1/S2 windows."""
    examples: list[dict[str, Any]] = []
    real_rgbs: list[np.ndarray] = []

    for d in sorted(trajs_root.iterdir()):
        tr_path = d / "trace.jsonl"
        if not tr_path.exists():
            continue
        rows = [json.loads(l) for l in tr_path.open()]
        loaded: list[tuple[dict[str, Any], np.ndarray]] = []
        for r in rows:
            fp = d / "frames" / str(r.get("frame_file", ""))
            if not fp.exists() or r.get("raw_error"):
                continue
            rgb = np.asarray(Image.open(fp).convert("RGB"))
            loaded.append((r, rgb))
            if len(real_rgbs) < 60:
                real_rgbs.append(rgb)
        if len(loaded) < 2:
            continue

        for win_start in range(0, len(loaded), max_window_steps):
            window = loaded[win_start : win_start + max_window_steps]
            if not window:
                continue
            msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
            imgs: list[Image.Image] = []
            prev_rgb: np.ndarray | None = None
            pframe_streak = 0

            for w_idx, (r, rgb) in enumerate(window):
                use_think = bool(r.get("thinking_used"))
                env_str = str(r.get("env_state", "")).strip()
                env_prefix = f"[{env_str}]\n" if env_str else ""
                instr = str(r.get("instruction", ""))

                raw_out = str(r.get("raw_output", "") or "")
                xml_src = raw_out if "<tool_call>" in raw_out else f"{XML_TOOL_PREFILL}\n{raw_out}"
                calls = parse_all_xml_tool_calls(xml_src)
                if not calls:
                    continue

                regs, area_ratio = build_pframe_regions(prev_rgb, rgb)
                is_pf = should_send_pframe(
                    step_count=w_idx,
                    use_thinking=use_think,
                    regions=regs,
                    area_ratio=area_ratio,
                    pframe_streak=pframe_streak,
                )

                prompt_text = f"{env_prefix}Task: {instr}" if w_idx == 0 else f"{env_prefix}Next action."
                if is_pf:
                    active_regs = regs
                    step_imgs = [rb.crop_from(rgb) for rb in regs]
                    content: list[dict[str, Any]] = []
                    for rb in regs:
                        content.append({"type": "text", "text": rb.tag()})
                        content.append({"type": "image"})
                    content.append({"type": "text", "text": prompt_text})
                    user_msg = {"role": "user", "content": content}
                    pframe_streak += 1
                else:
                    active_regs = []
                    step_imgs = [Image.fromarray(rgb)]
                    user_msg = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}
                    pframe_streak = 0

                rewritten = [rewrite_call_for_regions(c, active_regs) for c in calls]
                compact_line = "; ".join(format_compact_call(c) for c in rewritten)
                prev_rgb = rgb

                msgs.append(user_msg)
                imgs.extend(step_imgs)

                if not use_think:
                    target_suffix = f"{compact_line}\n<|im_end|>"
                else:
                    reas = str(r.get("reasoning", "") or "").strip()
                    target_suffix = f"{reas}\n</think>\n{compact_line}\n<|im_end|>"

                examples.append({
                    "messages": list(msgs),
                    "images": list(imgs),
                    "target_suffix": target_suffix,
                    "use_thinking": use_think,
                    "source": f"real:{d.name}:s{r['step']}:{'pf' if is_pf else 'if'}",
                })

                # Also add a compound click+type example whenever an S1 left_click is immediately followed by an S1 type!
                if (
                    not use_think
                    and w_idx + 1 < len(window)
                    and len(rewritten) == 1
                    and rewritten[0].get("action") == "left_click"
                ):
                    r_next = window[w_idx + 1][0]
                    if not r_next.get("thinking_used") and r_next.get("action") == "type":
                        nx_xml = str(r_next.get("raw_output", "") or "")
                        nx_src = nx_xml if "<tool_call>" in nx_xml else f"{XML_TOOL_PREFILL}\n{nx_xml}"
                        nx_calls = parse_all_xml_tool_calls(nx_src)
                        if nx_calls:
                            chain_line = f"{compact_line}; {format_compact_call(nx_calls[0])}"
                            examples.append({
                                "messages": list(msgs),
                                "images": list(imgs),
                                "target_suffix": f"{chain_line}\n<|im_end|>",
                                "use_thinking": False,
                                "source": f"real_chain:{d.name}:s{r['step']}",
                            })

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": compact_line}
                if use_think and r.get("reasoning"):
                    assistant_msg["reasoning_content"] = str(r["reasoning"])
                msgs.append(assistant_msg)

    return examples, real_rgbs


def build_compact_grounding_item(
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
        active_regs: list[RegionBox] = []
        images = [img0, img1]
        turn1_content: list[dict[str, Any]] = [
            {"type": "image"},
            {"type": "text", "text": "Next action."},
        ]
    else:
        active_regs = regs
        images = [img0, *[rb.crop_from(rgb1) for rb in regs]]
        turn1_content = []
        for rb in regs:
            turn1_content.append({"type": "text", "text": rb.tag()})
            turn1_content.append({"type": "image"})
        turn1_content.append({"type": "text", "text": "Next action."})

    enc_coord = encode_global_to_region_coord(gt_x, gt_y, active_regs, w, h)
    target_reg = enc_coord[0] if len(enc_coord) == 3 else 0
    compact_cmd = format_compact_call({"action": "left_click", "coordinate": enc_coord})
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: {instr}"}]},
        {"role": "assistant", "content": "wait()"},
        {"role": "user", "content": turn1_content},
    ]
    return {
        "messages": messages,
        "images": images,
        "target_suffix": f"{compact_cmd}\n<|im_end|>",
        "use_thinking": False,
        "regions": active_regs,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_box": gt_box,
        "target_reg": target_reg,
        "archetype": "unchanged_iframe" if force_unchanged_target else sample["archetype"],
        "source": "compact_synth",
    }


@torch.inference_mode()
def precompute_compact(
    model: Qwen3_5ForConditionalGeneration,
    processor: Any,
    item: dict[str, Any],
    *,
    for_train: bool,
    max_seq_len: int = 5600,
) -> dict[str, Any] | None:
    device = next(model.parameters()).device
    image_token_id = int(model.config.image_token_id)
    embed_tokens = model.get_input_embeddings()

    prompt_str = render_compact_prompt(processor, item["messages"], use_thinking=item["use_thinking"])
    full_str = (prompt_str + item["target_suffix"]) if for_train else prompt_str
    proc = processor(text=[full_str], images=item["images"], return_tensors="pt")
    if int(proc["input_ids"].shape[1]) > max_seq_len:
        return None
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
        if input_ids[0, :prompt_len].cpu().tolist() != p_ids[0].tolist():
            return None
    else:
        prompt_len = int(input_ids.shape[1])

    out = {
        "input_ids": input_ids[0].cpu(),
        "embeds": embeds[0].cpu(),
        "pos_3d": pos_3d[:, 0, :].cpu(),
        "prompt_len": prompt_len,
        "p_tokens": p_toks,
        "source": item.get("source", ""),
    }
    for k in ("regions", "gt_x", "gt_y", "gt_box", "target_reg", "archetype"):
        if k in item:
            out[k] = item[k]
    return out


@torch.inference_mode()
def greedy_decode_compact(model: Any, tokenizer: Any, embeds: torch.Tensor, pos_3d: torch.Tensor, max_new: int = 24) -> str:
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
        txt = tokenizer.decode(generated, skip_special_tokens=True)
        if "\n" in txt:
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
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


@torch.inference_mode()
def evaluate_compact_v2(model: Any, tokenizer: Any, cache_list: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    errs: list[float] = []
    box_hits = 0
    verb_ok = 0
    tok_lens: list[int] = []
    for idx, ex in enumerate(cache_list):
        embeds = ex["embeds"].unsqueeze(0).to(device)
        pos_3d = ex["pos_3d"].unsqueeze(1).to(device)
        raw = greedy_decode_compact(model, tokenizer, embeds, pos_3d)
        tok_lens.append(len(tokenizer(raw, add_special_tokens=False).input_ids))
        parsed = parse_compact_action(raw, 1280, 720, idx, regions=ex["regions"])
        want_rc = ex["target_reg"] > 0
        if (want_rc and raw.startswith("rc(")) or (not want_rc and raw.startswith("click(")):
            verb_ok += 1
        if parsed is not None and parsed.action == "left_click":
            err = math.hypot(parsed.x - ex["gt_x"], parsed.y - ex["gt_y"])
            gx0, gy0, gx1, gy1 = ex["gt_box"]
            if gx0 <= parsed.x <= gx1 and gy0 <= parsed.y <= gy1:
                box_hits += 1
        else:
            err = 999.0
        errs.append(err)
    valid_errs = [e for e in errs if e < 999.0]
    res = {
        "tag": tag,
        "n": len(cache_list),
        "out_tok_p50": round(statistics.median(tok_lens), 1) if tok_lens else 0.0,
        "err_p50_px": round(statistics.median(valid_errs), 1) if valid_errs else 999.0,
        "err_mean_px": round(statistics.mean(valid_errs), 1) if valid_errs else 999.0,
        "pct_within_5px": round(100.0 * sum(1 for e in valid_errs if e <= 5.0) / len(cache_list), 1),
        "box_hit_pct": round(100.0 * box_hits / len(cache_list), 1),
        "verb_sep_pct": round(100.0 * verb_ok / len(cache_list), 1),
    }
    print(f"EVAL[{tag}]: {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--trajs-dir", type=Path, required=True)
    parser.add_argument("--synth-size", type=int, default=200)
    parser.add_argument("--real-bg-size", type=int, default=120)
    parser.add_argument("--real-traj-repeat", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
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
    print(f"V2_MODEL_LOADED load_s={time.perf_counter()-t0:.1f} gb={torch.cuda.memory_allocated()/(1024**3):.2f}", flush=True)

    sys_prompt = build_system_prompt("compact", "browser", pframe_mode="multiregion")
    quads = [(x, y) for y in (150, 290, 440, 580) for x in (180, 460, 820, 1100)]

    real_examples, real_rgbs = build_compact_real_examples(args.trajs_dir, sys_prompt, max_window_steps=7)
    print(f"V2_REAL_TRAJS steps_incl_chains={len(real_examples)} real_bg={len(real_rgbs)}", flush=True)

    raw_train: list[dict[str, Any]] = []
    for _ in range(args.real_traj_repeat):
        raw_train.extend(real_examples)

    for i in range(args.real_bg_size):
        bg = real_rgbs[i % len(real_rgbs)]
        s = make_real_bg_mutation(bg, 70_000 + i, quadrant_hint=quads[i % len(quads)])
        raw_train.append(build_compact_grounding_item(s, sys_prompt, use_full_frame=(i % 6 == 0)))

    for i in range(args.synth_size):
        s = make_ui_mutation_sample(80_000 + i, quadrant_hint=quads[i % len(quads)])
        mod = i % 10
        if mod < 2:
            raw_train.append(build_compact_grounding_item(s, sys_prompt, use_full_frame=True))
        elif mod < 4:
            raw_train.append(build_compact_grounding_item(s, sys_prompt, use_full_frame=False, force_unchanged_target=True))
        else:
            raw_train.append(build_compact_grounding_item(s, sys_prompt, use_full_frame=False))

    eval_synth_raw = [make_ui_mutation_sample(100_000 + i, quadrant_hint=quads[i % len(quads)]) for i in range(32)]
    eval_p_items = [build_compact_grounding_item(s, sys_prompt, use_full_frame=False) for s in eval_synth_raw]
    eval_full_items = [build_compact_grounding_item(s, sys_prompt, use_full_frame=True) for s in eval_synth_raw]
    eval_r0_items = [build_compact_grounding_item(eval_synth_raw[i], sys_prompt, use_full_frame=False, force_unchanged_target=True) for i in range(8)]
    eval_realbg_items = [
        build_compact_grounding_item(
            make_real_bg_mutation(real_rgbs[(i * 3) % len(real_rgbs)], 200_000 + i, quadrant_hint=quads[i % len(quads)]),
            sys_prompt,
            use_full_frame=False,
        )
        for i in range(16)
    ]

    tc0 = time.perf_counter()
    train_cache = [e for item in raw_train if (e := precompute_compact(base_model, processor, item, for_train=True)) is not None]
    eval_p_cache = [e for item in eval_p_items if (e := precompute_compact(base_model, processor, item, for_train=False)) is not None]
    eval_full_cache = [e for item in eval_full_items if (e := precompute_compact(base_model, processor, item, for_train=False)) is not None]
    eval_r0_cache = [e for item in eval_r0_items if (e := precompute_compact(base_model, processor, item, for_train=False)) is not None]
    eval_realbg_cache = [e for item in eval_realbg_items if (e := precompute_compact(base_model, processor, item, for_train=False)) is not None]
    print(f"V2_CACHE_READY s={time.perf_counter()-tc0:.1f} train={len(train_cache)}", flush=True)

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
                        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
                    }
                    train_log.append(row)
                    print("V2_TRAIN_STEP:", json.dumps(row), flush=True)

        ep_eval = {
            "pframe_synth": evaluate_compact_v2(model, processor.tokenizer, eval_p_cache, tag=f"ep{ep+1}_pframe"),
            "pframe_realbg": evaluate_compact_v2(model, processor.tokenizer, eval_realbg_cache, tag=f"ep{ep+1}_realbg"),
            "full": evaluate_compact_v2(model, processor.tokenizer, eval_full_cache, tag=f"ep{ep+1}_full"),
            "region0": evaluate_compact_v2(model, processor.tokenizer, eval_r0_cache, tag=f"ep{ep+1}_region0"),
        }
        train_log.append({"epoch_eval": ep + 1, "eval": ep_eval})
        model.train()

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    print(f"V2_ADAPTER_SAVED {args.adapter_dir}", flush=True)

    summary = {
        "model": args.model,
        "train_examples": len(train_cache),
        "epochs": args.epochs,
        "train_wall_s": round(time.perf_counter() - t_train, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        "final_eval": ep_eval,
        "train_log": train_log,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("V2_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
