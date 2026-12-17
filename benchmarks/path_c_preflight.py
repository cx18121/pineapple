from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35_mod

from pineapple.backend import (
    XML_TOOL_PREFILL,
    build_computer_use_tool,
    build_system_prompt,
    parse_action_args,
    parse_xml_tool_call,
)
from pineapple.protocol import compute_dirty_tiles


def make_synthetic_ui_pair(
    idx: int,
    target_cx: int,
    target_cy: int,
    width: int = 1280,
    height: int = 720,
) -> tuple[np.ndarray, np.ndarray, str]:
    base = Image.new("RGB", (width, height), (244, 246, 250))
    d = ImageDraw.Draw(base)
    # Top navigation bar
    d.rectangle([0, 0, width, 54], fill=(24, 32, 48))
    d.text((24, 18), f"Pineapple Workspace  |  Dashboard #{idx + 1}", fill=(245, 248, 255))
    for i, lbl in enumerate(("Overview", "Orders", "Tasks", "Reports", "Settings")):
        x0 = 380 + i * 120
        d.rounded_rectangle([x0, 12, x0 + 96, 42], radius=6, fill=(43, 55, 78))
        d.text((x0 + 14, 20), lbl, fill=(225, 232, 245))
    # Left sidebar
    d.rectangle([0, 54, 210, height], fill=(232, 236, 243))
    for r in range(8):
        y0 = 80 + r * 64
        d.rounded_rectangle([18, y0, 192, y0 + 44], radius=6, fill=(255, 255, 255), outline=(206, 213, 224))
        d.text((34, y0 + 15), f"Section {r + 1}", fill=(55, 65, 81))
    # Main content grid cards (so global spatial landmarks exist across all 4 quadrants)
    for row in range(3):
        for col in range(3):
            cx0 = 240 + col * 340
            cy0 = 90 + row * 195
            d.rounded_rectangle([cx0, cy0, cx0 + 310, cy0 + 165], radius=10, fill=(255, 255, 255), outline=(209, 217, 230))
            d.rectangle([cx0 + 16, cy0 + 18, cx0 + 160, cy0 + 34], fill=(220, 226, 236))
            d.rectangle([cx0 + 16, cy0 + 48, cx0 + 280, cy0 + 62], fill=(236, 240, 247))
            d.rectangle([cx0 + 16, cy0 + 74, cx0 + 240, cy0 + 88], fill=(236, 240, 247))
            d.text((cx0 + 16, cy0 + 118), f"Card R{row + 1}C{col + 1}", fill=(100, 116, 139))

    # P-frame: spawn a crisp action popover/button centered at (target_cx, target_cy)
    p_img = base.copy()
    dp = ImageDraw.Draw(p_img)
    bw, bh = 144, 48
    x0 = max(4, min(width - bw - 4, target_cx - bw // 2))
    y0 = max(58, min(height - bh - 4, target_cy - bh // 2))
    x1, y1 = x0 + bw, y0 + bh
    # Small card container around the button
    dp.rounded_rectangle([max(0, x0 - 12), max(54, y0 - 28), min(width, x1 + 12), min(height, y1 + 12)], radius=8, fill=(255, 255, 255), outline=(37, 99, 235), width=2)
    dp.text((x0, max(58, y0 - 20)), "Action Required", fill=(30, 41, 59))
    dp.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(220, 38, 38), outline=(153, 27, 27), width=2)
    dp.text((x0 + 22, y0 + 17), "CONFIRM NOW", fill=(255, 255, 255))

    actual_cx = (x0 + x1) // 2
    actual_cy = (y0 + y1) // 2
    instr = "Click the red 'CONFIRM NOW' button that just appeared on screen."
    return np.asarray(base), np.asarray(p_img), f"{instr}|{actual_cx}|{actual_cy}"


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


def coarse_anchors(grid_h: int, grid_w: int, rows: int = 5, cols: int = 8) -> set[tuple[int, int]]:
    ys = np.linspace(0, grid_h - 1, rows).round().astype(int)
    xs = np.linspace(0, grid_w - 1, cols).round().astype(int)
    return {(int(y), int(x)) for y in ys for x in xs}


def select_pframe_indices(
    mode: str,
    dirty_coords: list[tuple[int, int]],
    grid_h: int,
    grid_w: int,
) -> tuple[list[int], list[int]]:
    total = grid_h * grid_w
    if mode == "full_frame":
        return list(range(total)), []
    if mode == "sparse_bare":
        kept = sorted({ty * grid_w + tx for ty, tx in dirty_coords if 0 <= ty < grid_h and 0 <= tx < grid_w})
        return kept, []
    if mode == "sparse_halo1_anchors":
        kept_set = expand_halo(dirty_coords, grid_h, grid_w, halo=1) | coarse_anchors(grid_h, grid_w, rows=5, cols=8)
        kept = sorted(ty * grid_w + tx for ty, tx in kept_set)
        return kept, []
    if mode == "sparse_pos_pad":
        # FocusUI-style: keep dirty+halo1 plus one run-end marker at the end of each skipped contiguous span.
        kept_set = expand_halo(dirty_coords, grid_h, grid_w, halo=1)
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
        all_idx = sorted(kept_idx | set(pad_idx))
        return all_idx, pad_idx
    raise ValueError(f"Unknown mode: {mode}")


@torch.inference_mode()
def greedy_decode_from_embeds(
    model: Qwen3_5ForConditionalGeneration,
    tokenizer: Any,
    inputs_embeds: torch.Tensor,
    pos_3d: torch.Tensor,
    max_new_tokens: int = 36,
) -> str:
    device = inputs_embeds.device
    seq_len = inputs_embeds.shape[1]
    text_pos = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1)
    pos_4d = torch.cat([text_pos, pos_3d], dim=0)

    out = model(
        inputs_embeds=inputs_embeds,
        position_ids=pos_4d,
        use_cache=True,
        logits_to_keep=1,
    )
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
        out = model(
            input_ids=tok_t,
            position_ids=step_pos_4d,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        text_so_far = tokenizer.decode(generated, skip_special_tokens=False)
        if "</tool_call>" in text_so_far or "</function>" in text_so_far:
            break

    return tokenizer.decode(generated, skip_special_tokens=False)


@torch.inference_mode()
def run_gate_2a(
    model: Qwen3_5ForConditionalGeneration,
    processor: Any,
    modes: list[str],
) -> dict[str, Any]:
    # 16 targets spanning 4 horizontal columns x 4 vertical bands (explicitly testing left vs right half x-drift)
    xs = [160, 440, 840, 1120]
    ys = [150, 290, 440, 590]
    cases = [(x, y) for y in ys for x in xs]

    sys_prompt = build_system_prompt("tool", "browser")
    tools = [build_computer_use_tool("browser")]
    image_token_id = int(model.config.image_token_id)
    embed_tokens = model.get_input_embeddings()
    device = next(model.parameters()).device

    results: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for idx, (tx, ty) in enumerate(cases):
        rgb0, rgb1, meta = make_synthetic_ui_pair(idx, tx, ty)
        instr, gt_x_s, gt_y_s = meta.split("|")
        gt_x, gt_y = int(gt_x_s), int(gt_y_s)
        dirty_coords, _, dirty_ratio = compute_dirty_tiles(rgb0, rgb1, tile_size=32)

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

        img0 = Image.fromarray(rgb0)
        img1 = Image.fromarray(rgb1)
        proc = processor(text=[prompt_str], images=[img0, img1], return_tensors="pt")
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
        img_embeds_list = vis_out.pooler_output
        assert len(img_embeds_list) == 2
        img1_emb, img2_emb = img_embeds_list[0], img_embeds_list[1]
        merge = int(model.config.vision_config.spatial_merge_size)
        grid_h = int(image_grid_thw[1, 1].item()) // merge
        grid_w = int(image_grid_thw[1, 2].item()) // merge
        n_img_toks = grid_h * grid_w
        assert img2_emb.shape[0] == n_img_toks

        dense_embeds = embed_tokens(input_ids).clone()
        img_mask = input_ids[0] == image_token_id
        img_positions = torch.nonzero(img_mask, as_tuple=False).squeeze(-1)
        assert img_positions.numel() == 2 * n_img_toks
        dense_embeds[0, img_positions[:n_img_toks]] = img1_emb.to(dense_embeds.dtype)
        dense_embeds[0, img_positions[n_img_toks:]] = img2_emb.to(dense_embeds.dtype)
        img2_start = int(img_positions[n_img_toks].item())
        img2_end = img2_start + n_img_toks

        for mode in modes:
            kept_local, pad_local = select_pframe_indices(mode, dirty_coords, grid_h, grid_w)
            seq_len = input_ids.shape[1]
            prefix_idx = list(range(0, img2_start))
            img2_idx = [img2_start + k for k in kept_local]
            suffix_idx = list(range(img2_end, seq_len))
            full_keep = torch.tensor(prefix_idx + img2_idx + suffix_idx, device=device, dtype=torch.long)

            embeds_m = dense_embeds[:, full_keep, :].clone()
            pos_m = pos_3d_dense[:, :, full_keep]
            # For sparse_pos_pad zero-shot check, put I-frame's neutral embedding at pad_local positions
            if mode == "sparse_pos_pad" and pad_local:
                local_to_pos = {k: len(prefix_idx) + i for i, k in enumerate(kept_local)}
                for pk in pad_local:
                    embeds_m[0, local_to_pos[pk]] = img1_emb[pk].to(embeds_m.dtype)

            raw_gen = greedy_decode_from_embeds(model, processor.tokenizer, embeds_m, pos_m)
            full_xml = XML_TOOL_PREFILL + raw_gen
            xml_args = parse_xml_tool_call(full_xml)
            parsed = parse_action_args(xml_args, 1280, 720, idx) if xml_args else None
            if parsed is not None and parsed.action == "left_click":
                dx = parsed.x - gt_x
                dy = parsed.y - gt_y
                err = math.hypot(dx, dy)
                hit = True
            else:
                dx = dy = err = 999.0
                hit = False
            row = {
                "idx": idx,
                "gt": [gt_x, gt_y],
                "half": "right" if gt_x >= 640 else "left",
                "pred": [parsed.x, parsed.y] if (parsed and parsed.action == "left_click") else None,
                "action": parsed.action if parsed else "unparsed",
                "dx": round(dx, 1),
                "dy": round(dy, 1),
                "err_px": round(err, 1),
                "p_tokens": len(kept_local),
                "dirty_ratio": round(dirty_ratio, 4),
                "hit": hit,
            }
            results[mode].append(row)
        print(
            f"CASE {idx:02d} gt=({gt_x:4d},{gt_y:3d}) | "
            + " | ".join(
                f"{m}: dx={results[m][-1]['dx']:+6.1f} dy={results[m][-1]['dy']:+6.1f} err={results[m][-1]['err_px']:5.1f} (tok={results[m][-1]['p_tokens']:3d})"
                for m in modes
            ),
            flush=True,
        )

    summary: dict[str, Any] = {}
    for m in modes:
        rows = results[m]
        valid = [r for r in rows if r["hit"]]
        left_dx = [r["dx"] for r in valid if r["half"] == "left"]
        right_dx = [r["dx"] for r in valid if r["half"] == "right"]
        errs = [r["err_px"] for r in valid]
        summary[m] = {
            "valid": len(valid),
            "total": len(rows),
            "p_tokens_mean": round(statistics.mean(r["p_tokens"] for r in rows), 1),
            "err_p50_px": round(statistics.median(errs), 1) if errs else 999.0,
            "err_mean_px": round(statistics.mean(errs), 1) if errs else 999.0,
            "left_dx_mean": round(statistics.mean(left_dx), 1) if left_dx else 999.0,
            "right_dx_mean": round(statistics.mean(right_dx), 1) if right_dx else 999.0,
            "dy_mean": round(statistics.mean(r["dy"] for r in valid), 1) if valid else 999.0,
            "pct_within_30px": round(100.0 * sum(1 for e in errs if e <= 30.0) / len(rows), 1),
        }
    return {"summary": summary, "cases": results}


def chunked_ce_loss(hidden: torch.Tensor, lm_head_weight: torch.Tensor, labels: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    valid_mask = shift_y != -100
    total_valid = int(valid_mask.sum().item())
    if total_valid == 0:
        return hidden.sum() * 0.0
    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    n = shift_h.shape[0]
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        yb = shift_y[s:e]
        if not (yb != -100).any():
            continue
        logits = F.linear(shift_h[s:e], lm_head_weight)
        total_loss = total_loss + F.cross_entropy(logits.float(), yb, ignore_index=-100, reduction="sum")
    return total_loss / float(total_valid)


def run_gate_2b(model: Qwen3_5ForConditionalGeneration, seq_lens: list[int]) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    # Freeze visual tower explicitly; adapt Attention + GDN(qkv, z, out_proj) + MLP (exclude in_proj_a/b, conv1d)
    for name, p in model.named_parameters():
        p.requires_grad = False

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
    ]
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        target_modules=target_modules,
        exclude_modules=r".*visual.*",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for _, p in trainable)
    assert not any("visual" in n for n, _ in trainable), "visual should be frozen"
    assert not any("in_proj_a" in n or "in_proj_b" in n or "conv1d" in n for n, _ in trainable), "in_proj_a/b/conv1d must be frozen"
    print(f"GATE2B_LORA trainable_tensors={len(trainable)} trainable_params={n_trainable:,}", flush=True)

    device = next(peft_model.parameters()).device
    hidden_size = int(peft_model.config.text_config.hidden_size)
    vocab_size = int(peft_model.config.text_config.vocab_size)

    def make_batch(seq_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(42)
        embeds = torch.randn((1, seq_len, hidden_size), device=device, dtype=torch.bfloat16, generator=gen) * 0.02
        # Sparse non-rectangular (4, 1, L) position_ids: [text_1d, T, H, W]
        text_1d = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1)
        t_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1)
        h_ids = t_ids.clone()
        w_ids = t_ids.clone()
        # Inject sparse P-frame coordinates in middle span [200..280)
        h_ids[0, 0, 200:280] = torch.randint(0, 23, (80,), device=device, generator=gen)
        w_ids[0, 0, 200:280] = torch.randint(0, 40, (80,), device=device, generator=gen)
        t_ids[0, 0, 200:280] = 200
        pos_4d = torch.cat([text_1d, t_ids, h_ids, w_ids], dim=0)
        labels = torch.full((1, seq_len), -100, device=device, dtype=torch.long)
        labels[0, -64:] = torch.randint(100, min(50000, vocab_size), (64,), device=device, generator=gen)
        return embeds, pos_4d, labels

    def run_one_bwd(use_fla: bool, seq_len: int) -> tuple[float, dict[str, torch.Tensor], float, float]:
        import fla.ops.gated_delta_rule as fla_gdr

        orig_fn = q35_mod.torch_chunk_gated_delta_rule
        if use_fla:
            def _fla_wrapper(
                query, key, value, g, beta,
                chunk_size=64, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kw
            ):
                return fla_gdr.chunk_gated_delta_rule(
                    query, key, value, g=g, beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu_seqlens,
                )
            q35_mod.torch_chunk_gated_delta_rule = _fla_wrapper

        peft_model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        embeds, pos_4d, labels = make_batch(seq_len)
        # Enable grad on inputs_embeds so gradient_checkpointing keeps grad graph on frozen bottom layers
        embeds = embeds.requires_grad_(True)

        t0 = time.perf_counter()
        try:
            out = peft_model.base_model.model.model(
                inputs_embeds=embeds,
                position_ids=pos_4d,
                use_cache=False,
            )
            lm_w = peft_model.base_model.model.lm_head.weight
            loss = chunked_ce_loss(out.last_hidden_state, lm_w, labels, chunk_size=1024)
            loss.backward()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            grads = {
                n: p.grad.detach().float().cpu().clone()
                for n, p in trainable
                if p.grad is not None and any(tag in n for tag in (".layers.0.", ".layers.3.", ".layers.31.", ".layers.63."))
            }
            return float(loss.item()), grads, peak_gb, dt
        finally:
            q35_mod.torch_chunk_gated_delta_rule = orig_fn

    # 1. Exact gradcheck at L=2048: pure PyTorch vs FLA 0.5.2 with gradient_checkpointing=True
    loss_pt, grads_pt, peak_pt_2k, dt_pt_2k = run_one_bwd(use_fla=False, seq_len=2048)
    print(f"GRADCHECK pure_torch L=2048 loss={loss_pt:.6f} peak_gb={peak_pt_2k:.2f} dt={dt_pt_2k:.2f}s", flush=True)
    loss_fla, grads_fla, peak_fla_2k, dt_fla_2k = run_one_bwd(use_fla=True, seq_len=2048)
    print(f"GRADCHECK fla_0.5.2  L=2048 loss={loss_fla:.6f} peak_gb={peak_fla_2k:.2f} dt={dt_fla_2k:.2f}s", flush=True)

    grad_diffs: list[dict[str, Any]] = []
    for k in sorted(grads_pt.keys()):
        if k not in grads_fla:
            continue
        a, b = grads_pt[k], grads_fla[k]
        diff = (a - b).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float((a - b).norm().item() / max(1e-8, a.norm().item()))
        cos = float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()) if a.norm().item() > 0 else 1.0
        grad_diffs.append({"name": k, "max_abs": round(max_abs, 6), "rel_l2": round(rel_l2, 6), "cos": round(cos, 6)})

    min_cos = min(d["cos"] for d in grad_diffs) if grad_diffs else 0.0
    max_rel_l2 = max(d["rel_l2"] for d in grad_diffs) if grad_diffs else 999.0
    print(
        f"GRADCHECK_SUMMARY loss_diff={abs(loss_pt - loss_fla):.6f} min_cos={min_cos:.6f} max_rel_l2={max_rel_l2:.6f}",
        flush=True,
    )

    # 2. Peak VRAM & step time sweep with AdamW + FLA 0.5.2 across sequence lengths
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-4)
    vram_sweep: list[dict[str, Any]] = []
    use_fla_sweep = min_cos >= 0.99
    for L in seq_lens:
        try:
            loss_v, _, peak_gb, dt = run_one_bwd(use_fla=use_fla_sweep, seq_len=L)
            opt.step()
            opt.zero_grad(set_to_none=True)
            peak_with_opt = torch.cuda.max_memory_allocated(device) / (1024**3)
            row = {"seq_len": L, "backend": "fla" if use_fla_sweep else "torch", "ok": True, "loss": round(loss_v, 4), "peak_gb": round(max(peak_gb, peak_with_opt), 2), "step_s": round(dt, 2)}
        except torch.cuda.OutOfMemoryError:
            row = {"seq_len": L, "backend": "fla" if use_fla_sweep else "torch", "ok": False, "error": "OOM"}
            gc.collect()
            torch.cuda.empty_cache()
        vram_sweep.append(row)
        print("VRAM_SWEEP:", json.dumps(row), flush=True)

    return {
        "trainable_params": n_trainable,
        "loss_pt": loss_pt,
        "loss_fla": loss_fla,
        "loss_diff": abs(loss_pt - loss_fla),
        "min_cos": min_cos,
        "max_rel_l2": max_rel_l2,
        "fla_gradcheck_passed": (min_cos >= 0.99 and abs(loss_pt - loss_fla) < 0.05),
        "sample_grad_diffs": grad_diffs[:12],
        "vram_sweep": vram_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-2a", action="store_true")
    parser.add_argument("--skip-2b", action="store_true")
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
    load_s = round(time.perf_counter() - t0, 1)
    alloc_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"MODEL_LOADED {args.model} load_s={load_s} alloc_gb={alloc_gb}", flush=True)

    out_data: dict[str, Any] = {"model": args.model, "load_s": load_s, "base_alloc_gb": alloc_gb}
    if not args.skip_2a:
        out_data["gate_2a"] = run_gate_2a(
            model,
            processor,
            modes=["full_frame", "sparse_bare", "sparse_halo1_anchors", "sparse_pos_pad"],
        )
        print("GATE_2A_SUMMARY:", json.dumps(out_data["gate_2a"]["summary"]), flush=True)
    if not args.skip_2b:
        out_data["gate_2b"] = run_gate_2b(model, seq_lens=[2048, 4096, 6144, 8192])
        print("GATE_2B_SUMMARY:", json.dumps({k: v for k, v in out_data["gate_2b"].items() if k != "sample_grad_diffs"}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2) + "\n")
    print("PATH_C_PREFLIGHT_DONE", flush=True)


if __name__ == "__main__":
    main()
