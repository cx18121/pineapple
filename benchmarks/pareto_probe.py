from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from pineapple.backend import (
    COMPUTER_USE_TOOL,
    XML_TOOL_PREFILL,
    ActionResult,
    build_system_prompt,
    parse_action_args,
    parse_xml_tool_call,
)
from pineapple.protocol import compute_dirty_tiles, pad_to_tile


def load_aim_frames(frames_dir: Path, limit: int) -> list[tuple[str, np.ndarray]]:
    paths = sorted(glob.glob(str(frames_dir / "step_[0-9][0-9][0-9].jpg")))[:limit]
    return [(Path(p).name, np.asarray(Image.open(p).convert("RGB"))) for p in paths]


def load_workflow_gt(gt_dir: Path) -> list[dict[str, Any]]:
    items = json.loads((gt_dir / "boxes.json").read_text())
    for it in items:
        it["rgb"] = np.asarray(Image.open(gt_dir / it["file"]).convert("RGB"))
    return items


def stamp_nonce(rgb: np.ndarray, nonce: int) -> np.ndarray:
    out = rgb.copy()
    out[:8, :8, 0] = (nonce * 53 + 17) % 256
    out[:8, :8, 1] = (nonce * 97 + 41) % 256
    out[:8, :8, 2] = (nonce * 151 + 73) % 256
    return out


def resize_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC))


def select_salient_tiles(rgb: np.ndarray, keep_ratio: float, tile_size: int = 32) -> np.ndarray:
    padded = pad_to_tile(rgb, tile_size)
    h, w, _ = padded.shape
    th, tw = h // tile_size, w // tile_size
    n_tiles = th * tw
    if keep_ratio >= 0.999:
        return np.ones(n_tiles, dtype=bool)
    tiles = padded.reshape(th, tile_size, tw, tile_size, 3).transpose(0, 2, 1, 3, 4).reshape(n_tiles, -1, 3).astype(np.float32)
    scores = tiles.std(axis=1).mean(axis=1)
    k = max(4, min(n_tiles, int(round(n_tiles * keep_ratio))))
    keep = np.zeros(n_tiles, dtype=bool)
    anchors = [0, tw - 1, (th - 1) * tw, n_tiles - 1]
    for a in anchors:
        keep[a] = True
    remaining = k - int(keep.sum())
    if remaining > 0:
        masked_scores = np.where(keep, -1.0, scores)
        top_idx = np.argpartition(masked_scores, -remaining)[-remaining:]
        keep[top_idx] = True
    return keep


def extract_dirty_crop(
    prev_rgb: np.ndarray,
    rgb: np.ndarray,
    tile_size: int = 32,
    mean_threshold: float = 3.0,
    pad_tiles: int = 2,
    min_dim: int = 256,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    h, w, _ = rgb.shape
    coords, _, dr = compute_dirty_tiles(prev_rgb, rgb, tile_size=tile_size, mean_threshold=mean_threshold)
    if not coords or dr > 0.35:
        return None
    ys = [ty for ty, _ in coords]
    xs = [tx for _, tx in coords]
    y0 = max(0, (min(ys) - pad_tiles) * tile_size)
    x0 = max(0, (min(xs) - pad_tiles) * tile_size)
    y1 = min(h, (max(ys) + pad_tiles + 1) * tile_size)
    x1 = min(w, (max(xs) + pad_tiles + 1) * tile_size)
    if (y1 - y0) < min_dim:
        cy = (y0 + y1) // 2
        y0 = max(0, min(h - min_dim, cy - min_dim // 2))
        y1 = min(h, y0 + min_dim)
    if (x1 - x0) < min_dim:
        cx = (x0 + x1) // 2
        x0 = max(0, min(w - min_dim, cx - min_dim // 2))
        x1 = min(w, x0 + min_dim)
    y0 = (y0 // tile_size) * tile_size
    x0 = (x0 // tile_size) * tile_size
    y1 = min(h, ((y1 + tile_size - 1) // tile_size) * tile_size)
    x1 = min(w, ((x1 + tile_size - 1) // tile_size) * tile_size)
    return np.ascontiguousarray(rgb[y0:y1, x0:x1]), (x0, y0, x1, y1)


def remap_crop_norm_to_full(norm_x: int, norm_y: int, box: tuple[int, int, int, int]) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    px = x0 + int(round((norm_x / 1000.0) * (x1 - x0)))
    py = y0 + int(round((norm_y / 1000.0) * (y1 - y0)))
    return px, py


def run_dry_check(aim_dir: Path, wf_dir: Path) -> dict[str, Any]:
    aim = load_aim_frames(aim_dir, 15)
    wf = load_workflow_gt(wf_dir)
    wf_kept: dict[str, int] = {}
    for ratio in (0.50, 0.35, 0.25):
        hits = 0
        for item in wf:
            rgb = item["rgb"]
            keep = select_salient_tiles(rgb, ratio, tile_size=32)
            tw = pad_to_tile(rgb, 32).shape[1] // 32
            cx, cy = int(item["box"]["cx"]), int(item["box"]["cy"])
            tidx = (cy // 32) * tw + (cx // 32)
            if keep[tidx]:
                hits += 1
        wf_kept[f"keep_{int(ratio * 100)}pct"] = hits

    crop_tokens: list[int] = []
    for i in range(1, len(aim)):
        c = extract_dirty_crop(aim[i - 1][1], aim[i][1])
        if c is not None:
            crop_rgb, box = c
            ch, cw, _ = pad_to_tile(crop_rgb, 32).shape
            crop_tokens.append((ch // 32) * (cw // 32))
            rx, ry = remap_crop_norm_to_full(500, 500, box)
            assert abs(rx - (box[0] + box[2]) // 2) <= 1 and abs(ry - (box[1] + box[3]) // 2) <= 1

    return {
        "aim_frames": len(aim),
        "wf_frames": len(wf),
        "wf_gt_center_tile_retained_out_of_4": wf_kept,
        "dirty_crop_count": len(crop_tokens),
        "dirty_crop_tokens_p50": int(np.percentile(crop_tokens, 50)) if crop_tokens else 0,
        "dirty_crop_tokens_p90": int(np.percentile(crop_tokens, 90)) if crop_tokens else 0,
        "full_frame_tokens": 1040,
    }


def _build_native_s1_prompt(tokenizer: Any, sys_prompt: str, instruction: str) -> str:
    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Task: {instruction}"},
            ],
        },
        {"role": "assistant", "content": XML_TOOL_PREFILL},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tools=[COMPUTER_USE_TOOL],
        tokenize=False,
        continue_final_message=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )


def _parse_prefilled_xml(text: str, width: int, height: int) -> ActionResult:
    full_xml = f"{XML_TOOL_PREFILL}{text}\n</function>\n</tool_call>"
    args = parse_xml_tool_call(full_xml)
    if args is None:
        return ActionResult(frame_id=0, action="wait", raw_error=f"unparsed:{text[:80]}")
    return parse_action_args(args, width, height, 0)


def run_model_sweep(
    model_id: str,
    aim_dir: Path,
    wf_dir: Path,
    resolutions: list[tuple[int, int]],
    ref_aim_file: Path | None,
    save_aim_ref: Path | None,
    use_mtp: bool,
    test_dirty_crop: bool,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    aim = load_aim_frames(aim_dir, 15)
    wf = load_workflow_gt(wf_dir)
    aim_h, aim_w, _ = aim[0][1].shape
    ref_aim_pts: dict[str, tuple[int, int]] | None = None
    if ref_aim_file and ref_aim_file.exists():
        raw_ref = json.loads(ref_aim_file.read_text())
        ref_aim_pts = {k: (int(v[0]), int(v[1])) for k, v in raw_ref.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    sys_prompt = build_system_prompt("tool", "browser")
    aim_instruction = "Click the white and blue target circle on the Aim Trainer immediately."
    aim_prompt = _build_native_s1_prompt(tokenizer, sys_prompt, aim_instruction)

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "limit_mm_per_prompt": {"image": 1},
    }
    if use_mtp:
        llm_kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=48, stop=["</function>"])

    # Warmup
    llm.generate(
        [{"prompt": aim_prompt, "multi_modal_data": {"image": Image.fromarray(aim[0][1])}}],
        sp,
        use_tqdm=False,
    )

    nonce = 1
    results_by_res: list[dict[str, Any]] = []
    saved_ref: dict[str, list[int]] = {}

    for rw, rh in resolutions:
        vis_tokens = (rw // 32) * (rh // 32)
        aim_c1_ms: list[float] = []
        aim_preds: dict[str, tuple[int, int]] = {}
        aim_errs: list[float] = []
        aim_parsed = 0

        for fname, rgb in aim:
            img = Image.fromarray(resize_rgb(stamp_nonce(rgb, nonce), rw, rh))
            nonce += 1
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": aim_prompt, "multi_modal_data": {"image": img}}], sp, use_tqdm=False)
            aim_c1_ms.append((time.perf_counter() - t0) * 1000.0)
            res = _parse_prefilled_xml(out[0].outputs[0].text, aim_w, aim_h)
            if res.action == "left_click":
                aim_parsed += 1
                aim_preds[fname] = (res.x, res.y)
                if ref_aim_pts and fname in ref_aim_pts:
                    rx, ry = ref_aim_pts[fname]
                    aim_errs.append(float(np.hypot(res.x - rx, res.y - ry)))
            else:
                aim_errs.append(999.0)

        if save_aim_ref and (rw, rh) == (1280, 832):
            saved_ref = {k: [v[0], v[1]] for k, v in aim_preds.items()}
            if ref_aim_pts is None:
                ref_aim_pts = dict(aim_preds)
                aim_errs = [0.0] * len(aim_preds)

        # Saturated batch throughput (c=16 unique frames x 2 batches = 32 turns)
        batch_reqs = []
        for idx in range(16):
            _, rgb = aim[idx % len(aim)]
            img = Image.fromarray(resize_rgb(stamp_nonce(rgb, nonce), rw, rh))
            nonce += 1
            batch_reqs.append({"prompt": aim_prompt, "multi_modal_data": {"image": img}})
        t_b0 = time.perf_counter()
        _ = llm.generate(batch_reqs, sp, use_tqdm=False)
        b_wall = time.perf_counter() - t_b0
        c16_tps = 16.0 / max(b_wall, 1e-6)

        # Workflow small-button ground-truth accuracy
        wf_hits = 0
        wf_errs: list[float] = []
        wf_details: list[dict[str, Any]] = []
        for item in wf:
            wf_prompt = _build_native_s1_prompt(tokenizer, sys_prompt, item["prompt"])
            w_h = int(round(rw * item["height"] / item["width"]))
            w_h = max(32, (w_h // 32) * 32)
            img = Image.fromarray(resize_rgb(stamp_nonce(item["rgb"], nonce), rw, w_h))
            nonce += 1
            out = llm.generate([{"prompt": wf_prompt, "multi_modal_data": {"image": img}}], sp, use_tqdm=False)
            res = _parse_prefilled_xml(out[0].outputs[0].text, item["width"], item["height"])
            box = item["box"]
            in_box = (
                res.action == "left_click"
                and (box["x0"] - 4 <= res.x <= box["x1"] + 4)
                and (box["y0"] - 4 <= res.y <= box["y1"] + 4)
            )
            err = float(np.hypot(res.x - box["cx"], res.y - box["cy"])) if res.action == "left_click" else 999.0
            if in_box:
                wf_hits += 1
            wf_errs.append(err)
            wf_details.append({"file": item["file"], "in_box": in_box, "pred": [res.x, res.y], "err_px": round(err, 1)})

        row: dict[str, Any] = {
            "resolution": f"{rw}x{rh}",
            "visual_tokens": vis_tokens,
            "c1_p50_ms": round(float(np.percentile(aim_c1_ms, 50)), 2),
            "c1_p95_ms": round(float(np.percentile(aim_c1_ms, 95)), 2),
            "c16_turns_per_s": round(c16_tps, 2),
            "aim_parsed_rate": round(aim_parsed / len(aim), 3),
            "wf_box_hits": wf_hits,
            "wf_total": len(wf),
            "wf_err_p50_px": round(float(np.percentile(wf_errs, 50)), 1),
            "wf_details": wf_details,
        }
        if aim_errs:
            row["aim_err_p50_px"] = round(float(np.percentile(aim_errs, 50)), 1)
            row["aim_err_max_px"] = round(float(np.max(aim_errs)), 1)
            row["aim_within_15px"] = round(sum(1 for e in aim_errs if e <= 15.0) / len(aim_errs), 3)
            row["aim_within_35px"] = round(sum(1 for e in aim_errs if e <= 35.0) / len(aim_errs), 3)
        results_by_res.append(row)

    if save_aim_ref and saved_ref:
        save_aim_ref.parent.mkdir(parents=True, exist_ok=True)
        save_aim_ref.write_text(json.dumps(saved_ref, indent=2) + "\n")
        if ref_aim_pts is None:
            ref_aim_pts = {k: (v[0], v[1]) for k, v in saved_ref.items()}

    crop_summary: dict[str, Any] | None = None
    if test_dirty_crop and ref_aim_pts:
        crop_ms: list[float] = []
        crop_errs: list[float] = []
        crop_toks: list[int] = []
        crop_batch_reqs = []
        for i in range(1, len(aim)):
            fname, rgb = aim[i]
            ext = extract_dirty_crop(aim[i - 1][1], rgb, pad_tiles=2, min_dim=256)
            if ext is None or fname not in ref_aim_pts:
                continue
            crop_rgb, box = ext
            crop_rgb = stamp_nonce(crop_rgb, nonce)
            nonce += 1
            ch, cw, _ = pad_to_tile(crop_rgb, 32).shape
            crop_toks.append((ch // 32) * (cw // 32))
            img = Image.fromarray(crop_rgb)
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": aim_prompt, "multi_modal_data": {"image": img}}], sp, use_tqdm=False)
            crop_ms.append((time.perf_counter() - t0) * 1000.0)
            res = _parse_prefilled_xml(out[0].outputs[0].text, cw, ch)
            if res.action == "left_click":
                fx, fy = remap_crop_norm_to_full(res.norm_x, res.norm_y, box)
                rx, ry = ref_aim_pts[fname]
                crop_errs.append(float(np.hypot(fx - rx, fy - ry)))
            else:
                crop_errs.append(999.0)
            crop_batch_reqs.append({"prompt": aim_prompt, "multi_modal_data": {"image": Image.fromarray(stamp_nonce(crop_rgb, nonce))}})
            nonce += 1
        while len(crop_batch_reqs) < 16 and crop_batch_reqs:
            crop_batch_reqs.append(crop_batch_reqs[len(crop_batch_reqs) % len(crop_batch_reqs)])
        t_cb0 = time.perf_counter()
        _ = llm.generate(crop_batch_reqs[:16], sp, use_tqdm=False)
        cb_tps = 16.0 / max(time.perf_counter() - t_cb0, 1e-6)
        crop_summary = {
            "frames": len(crop_ms),
            "crop_tokens_p50": int(np.percentile(crop_toks, 50)) if crop_toks else 0,
            "c1_p50_ms": round(float(np.percentile(crop_ms, 50)), 2) if crop_ms else 0.0,
            "c16_turns_per_s": round(cb_tps, 2),
            "err_p50_px": round(float(np.percentile(crop_errs, 50)), 1) if crop_errs else 0.0,
            "err_max_px": round(float(np.max(crop_errs)), 1) if crop_errs else 0.0,
            "within_15px": round(sum(1 for e in crop_errs if e <= 15.0) / max(1, len(crop_errs)), 3),
            "within_35px": round(sum(1 for e in crop_errs if e <= 35.0) / max(1, len(crop_errs)), 3),
        }

    return {
        "model": model_id,
        "mtp": use_mtp,
        "resolutions": results_by_res,
        "dirty_crop": crop_summary,
    }


def run_mrope_prune(
    model_id: str,
    aim_dir: Path,
    wf_dir: Path,
    ref_aim_file: Path,
    keep_ratios: list[float],
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    aim = load_aim_frames(aim_dir, 10)
    wf = load_workflow_gt(wf_dir)
    raw_ref = json.loads(ref_aim_file.read_text())
    ref_aim_pts = {k: (int(v[0]), int(v[1])) for k, v in raw_ref.items()}

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device
    sys_prompt = build_system_prompt("tool", "browser")
    image_token_id = int(getattr(model.config, "image_token_id", processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")))

    def eval_one(rgb: np.ndarray, instruction: str, keep_ratio: float) -> tuple[ActionResult, float, int, int]:
        padded = pad_to_tile(rgb, 32)
        h, w, _ = rgb.shape
        prompt = _build_native_s1_prompt(processor.tokenizer, sys_prompt, instruction)
        inputs = processor(text=[prompt], images=[Image.fromarray(padded)], return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"].to(dtype=torch.bfloat16)
        grid_thw = inputs["image_grid_thw"]

        with torch.inference_mode():
            inner = model.model
            embed_fn = inner.get_input_embeddings()
            inputs_embeds = embed_fn(input_ids)
            vis_out = inner.visual(pixel_values, grid_thw=grid_thw)
            img_embeds = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out
            img_embeds = img_embeds.to(dtype=inputs_embeds.dtype, device=device)

            img_mask = input_ids[0] == image_token_id
            n_img = int(img_mask.sum().item())
            inputs_embeds[0, img_mask] = img_embeds[:n_img]

            mm_types = inputs.get("mm_token_type_ids")
            if mm_types is None:
                mm_types = (input_ids == image_token_id).long()
            pos_ids, rope_deltas = inner.get_rope_index(
                input_ids=input_ids,
                mm_token_type_ids=mm_types,
                image_grid_thw=grid_thw,
                attention_mask=inputs["attention_mask"],
            )
            inner.rope_deltas = rope_deltas

            keep_tiles = select_salient_tiles(padded, keep_ratio, tile_size=32)
            seq_keep = torch.ones(input_ids.shape[1], dtype=torch.bool, device=device)
            img_positions = torch.nonzero(img_mask, as_tuple=False).squeeze(-1)
            seq_keep[img_positions] = torch.from_numpy(keep_tiles[: len(img_positions)]).to(device)

            pruned_embeds = inputs_embeds[:, seq_keep, :]
            pruned_pos = pos_ids[:, :, seq_keep]
            pruned_attn = torch.ones((1, pruned_embeds.shape[1]), dtype=torch.long, device=device)
            kept_img = int(keep_tiles[: len(img_positions)].sum())

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(
                inputs_embeds=pruned_embeds,
                position_ids=pruned_pos,
                attention_mask=pruned_attn,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0

        gen_text = processor.tokenizer.decode(out_ids[0], skip_special_tokens=False)
        if "</function>" in gen_text:
            gen_text = gen_text.split("</function>")[0]
        res = _parse_prefilled_xml(gen_text, w, h)
        return res, ms, kept_img, n_img

    # Warmup
    eval_one(aim[0][1], "Click the white and blue target circle on the Aim Trainer immediately.", 1.0)

    out_rows: list[dict[str, Any]] = []
    for ratio in keep_ratios:
        aim_errs: list[float] = []
        aim_ms: list[float] = []
        kept_counts: list[int] = []
        for fname, rgb in aim:
            res, ms, k_img, _ = eval_one(rgb, "Click the white and blue target circle on the Aim Trainer immediately.", ratio)
            aim_ms.append(ms)
            kept_counts.append(k_img)
            rx, ry = ref_aim_pts[fname]
            err = float(np.hypot(res.x - rx, res.y - ry)) if res.action == "left_click" else 999.0
            aim_errs.append(err)
        wf_hits = 0
        wf_errs: list[float] = []
        for item in wf:
            res, _, _, _ = eval_one(item["rgb"], item["prompt"], ratio)
            box = item["box"]
            in_box = (
                res.action == "left_click"
                and (box["x0"] - 4 <= res.x <= box["x1"] + 4)
                and (box["y0"] - 4 <= res.y <= box["y1"] + 4)
            )
            if in_box:
                wf_hits += 1
            wf_errs.append(float(np.hypot(res.x - box["cx"], res.y - box["cy"])) if res.action == "left_click" else 999.0)
        out_rows.append(
            {
                "keep_ratio": ratio,
                "kept_visual_tokens": int(np.median(kept_counts)),
                "hf_gen_p50_ms": round(float(np.percentile(aim_ms, 50)), 2),
                "aim_err_p50_px": round(float(np.percentile(aim_errs, 50)), 1),
                "aim_err_max_px": round(float(np.max(aim_errs)), 1),
                "aim_within_15px": round(sum(1 for e in aim_errs if e <= 15.0) / len(aim_errs), 3),
                "aim_within_35px": round(sum(1 for e in aim_errs if e <= 35.0) / len(aim_errs), 3),
                "wf_box_hits": wf_hits,
                "wf_total": len(wf),
                "wf_err_p50_px": round(float(np.percentile(wf_errs, 50)), 1),
            }
        )

    return {"model": model_id, "mrope_pruning": out_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dry = sub.add_parser("dry-check")
    p_dry.add_argument("--aim-dir", type=Path, required=True)
    p_dry.add_argument("--wf-dir", type=Path, required=True)

    p_sw = sub.add_parser("model-sweep")
    p_sw.add_argument("--model", required=True)
    p_sw.add_argument("--aim-dir", type=Path, required=True)
    p_sw.add_argument("--wf-dir", type=Path, required=True)
    p_sw.add_argument("--resolutions", nargs="+", default=["1280x832", "960x640", "640x416"])
    p_sw.add_argument("--ref-aim-file", type=Path, default=None)
    p_sw.add_argument("--save-aim-ref", type=Path, default=None)
    p_sw.add_argument("--no-mtp", action="store_true")
    p_sw.add_argument("--dirty-crop", action="store_true")
    p_sw.add_argument("--out", type=Path, default=None)

    p_pr = sub.add_parser("mrope-prune")
    p_pr.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p_pr.add_argument("--aim-dir", type=Path, required=True)
    p_pr.add_argument("--wf-dir", type=Path, required=True)
    p_pr.add_argument("--ref-aim-file", type=Path, required=True)
    p_pr.add_argument("--keep-ratios", nargs="+", type=float, default=[1.0, 0.5, 0.35, 0.25])
    p_pr.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "dry-check":
        res = run_dry_check(args.aim_dir, args.wf_dir)
    elif args.cmd == "model-sweep":
        res_list = [tuple(map(int, r.split("x"))) for r in args.resolutions]
        res = run_model_sweep(
            args.model,
            args.aim_dir,
            args.wf_dir,
            res_list,
            args.ref_aim_file,
            args.save_aim_ref,
            use_mtp=not args.no_mtp,
            test_dirty_crop=args.dirty_crop,
        )
    else:
        res = run_mrope_prune(args.model, args.aim_dir, args.wf_dir, args.ref_aim_file, args.keep_ratios)

    text = json.dumps(res, indent=2)
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
