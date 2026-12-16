from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image

from pineapple.backend import (
    COMPACT_ACTION_REGEX,
    COMPUTER_USE_TOOL,
    ActionResult,
    build_system_prompt,
    encode_jpeg_data_url,
    parse_action_args,
    parse_compact_action,
    parse_xml_tool_call,
)
from pineapple.protocol import compute_dirty_tiles, pad_to_tile


XML_ACTION_PREFIX = "<tool_call>\n<function=computer_use>\n<parameter=action>\n"
XML_PREFILL_NO_NL = "<tool_call>\n<function=computer_use>\n<parameter=action>"
XML_PARAM_TEMPLATES: dict[str, tuple[str, str, list[str]]] = {
    "left_click": ("\n</parameter>\n<parameter=coordinate>\n[", "]", ["]"]),
    "double_click": ("\n</parameter>\n<parameter=coordinate>\n[", "]", ["]"]),
    "right_click": ("\n</parameter>\n<parameter=coordinate>\n[", "]", ["]"]),
    "type": ("\n</parameter>\n<parameter=text>\n", "", ["\n</parameter>"]),
    "key": ("\n</parameter>\n<parameter=keys>\n[", "]", ["]"]),
    "scroll": ("\n</parameter>\n<parameter=coordinate>\n[", "", ["\n</function>"]),
    "terminate": ("\n</parameter>\n<parameter=status>\n", "", ["\n</parameter>"]),
    "wait": ("", "", []),
}
XML_CLOSING_SUFFIX = "\n</parameter>\n</function>\n</tool_call>"


def patchify_rgb_numpy(
    rgb: np.ndarray,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    tile_size = patch_size * merge_size
    padded = pad_to_tile(rgb, tile_size)
    h, w, _ = padded.shape
    grid_h, grid_w = h // patch_size, w // patch_size
    norm = (padded.astype(np.float32) / 255.0 - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    chw = np.transpose(norm, (2, 0, 1))
    blocks = chw.reshape(
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    blocks = np.transpose(blocks, (1, 4, 2, 5, 0, 3, 6))
    temporal = np.repeat(blocks[:, :, :, :, :, None, :, :], temporal_patch_size, axis=5)
    flat = temporal.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    return np.ascontiguousarray(flat), (1, grid_h, grid_w)


def scatter_dirty_tiles_numpy(
    base_patches: np.ndarray,
    tiles_w: int,
    coords: list[tuple[int, int]],
    tiles_rgb: np.ndarray,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> np.ndarray:
    out = base_patches.copy()
    if not coords:
        return out
    norm = (tiles_rgb.astype(np.float32) / 255.0 - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    nchw = np.transpose(norm, (0, 3, 1, 2))
    blocks = nchw.reshape(len(coords), 3, merge_size, patch_size, merge_size, patch_size)
    blocks = np.transpose(blocks, (0, 2, 4, 1, 3, 5))
    temporal = np.repeat(blocks[:, :, :, :, None, :, :], temporal_patch_size, axis=4)
    flat = temporal.reshape(len(coords), merge_size * merge_size, 3 * temporal_patch_size * patch_size * patch_size)
    tiles_view = out.reshape(-1, merge_size * merge_size, flat.shape[-1])
    tile_indices = np.array([ty * tiles_w + tx for ty, tx in coords], dtype=np.int64)
    tiles_view[tile_indices] = flat
    return out


def expand_tile_halo(
    coords: list[tuple[int, int]],
    tiles_h: int,
    tiles_w: int,
    halo: int,
) -> list[tuple[int, int]]:
    if halo <= 0 or not coords:
        return sorted(set(coords))
    expanded: set[tuple[int, int]] = set()
    for ty, tx in coords:
        for dy in range(-halo, halo + 1):
            ny = ty + dy
            if 0 <= ny < tiles_h:
                for dx in range(-halo, halo + 1):
                    nx = tx + dx
                    if 0 <= nx < tiles_w:
                        expanded.add((ny, nx))
    return sorted(expanded)


def tile_coords_to_patch_indices(coords: list[tuple[int, int]], tiles_w: int, merge_size: int = 2) -> np.ndarray:
    group = merge_size * merge_size
    tile_ids = np.array([ty * tiles_w + tx for ty, tx in coords], dtype=np.int64)
    offsets = np.arange(group, dtype=np.int64)[None, :]
    return (tile_ids[:, None] * group + offsets).reshape(-1)


def reconstruct_xml_from_2hop(action_name: str, param_text: str) -> str:
    clean_action = action_name.strip().splitlines()[0].strip() if action_name.strip() else "wait"
    tpl = XML_PARAM_TEMPLATES.get(clean_action)
    if tpl is None:
        return f"{XML_ACTION_PREFIX}{clean_action}{XML_CLOSING_SUFFIX}"
    mid, close_tok, _ = tpl
    if not mid:
        return f"{XML_ACTION_PREFIX}{clean_action}{XML_CLOSING_SUFFIX}"
    if clean_action == "scroll":
        return f"{XML_ACTION_PREFIX}{clean_action}{mid}{param_text}\n</function>\n</tool_call>"
    return f"{XML_ACTION_PREFIX}{clean_action}{mid}{param_text}{close_tok}{XML_CLOSING_SUFFIX}"


def load_sequence(frames_dir: Path, limit: int) -> list[tuple[str, np.ndarray]]:
    paths = sorted(glob.glob(str(frames_dir / "step_[0-9][0-9][0-9].jpg")))
    if not paths:
        paths = sorted(glob.glob(str(frames_dir / "*.jpg")) + glob.glob(str(frames_dir / "*.png")))
    paths = paths[:limit]
    return [(Path(p).name, np.asarray(Image.open(p).convert("RGB"))) for p in paths]


def run_dry_check(frames_dir: Path, limit: int) -> dict[str, Any]:
    seq = load_sequence(frames_dir, limit)
    if len(seq) < 2:
        raise RuntimeError(f"Need at least 2 frames in {frames_dir}, found {len(seq)}")
    base_patches, grid_thw = patchify_rgb_numpy(seq[0][1])
    tiles_h, tiles_w = grid_thw[1] // 2, grid_thw[2] // 2
    max_scatter_err = 0.0
    dirty_fracs: list[float] = []
    halo1_fracs: list[float] = []
    prev_rgb = seq[0][1]
    prev_patches = base_patches
    for _, rgb in seq[1:]:
        coords, tiles_rgb, dr = compute_dirty_tiles(prev_rgb, rgb, tile_size=32, mean_threshold=0.0)
        scattered = scatter_dirty_tiles_numpy(prev_patches, tiles_w, coords, tiles_rgb)
        full, _ = patchify_rgb_numpy(rgb)
        err = float(np.max(np.abs(scattered - full)))
        max_scatter_err = max(max_scatter_err, err)
        coords_t3, _, dr_t3 = compute_dirty_tiles(prev_rgb, rgb, tile_size=32, mean_threshold=3.0)
        halo1 = expand_tile_halo(coords_t3, tiles_h, tiles_w, halo=1)
        dirty_fracs.append(dr_t3)
        halo1_fracs.append(len(halo1) / (tiles_h * tiles_w))
        prev_rgb = rgb
        prev_patches = full

    xml_cases = [
        ("left_click", "412, 418", "left_click", (412, 418)),
        ("double_click", "500, 300", "double_click", (500, 300)),
        ("type", "https://humanbenchmark.com/tests/aim", "type", (0, 0)),
        ("key", '"cmd", "space"', "key", (0, 0)),
        ("terminate", "success", "terminate", (0, 0)),
        ("wait", "", "wait", (0, 0)),
    ]
    for act_name, param_body, exp_act, exp_norm in xml_cases:
        xml = reconstruct_xml_from_2hop(act_name, param_body)
        args = parse_xml_tool_call(xml)
        assert args is not None, f"failed to parse reconstructed xml: {xml}"
        res = parse_action_args(args, 1280, 832, 0)
        assert res.action == exp_act, f"{act_name}: {res}"
        if exp_norm != (0, 0):
            assert (res.norm_x, res.norm_y) == exp_norm, f"{act_name}: {(res.norm_x, res.norm_y)}"

    return {
        "frames_checked": len(seq),
        "grid_thw": list(grid_thw),
        "tiles_hw": [tiles_h, tiles_w],
        "max_patch_scatter_abs_err": max_scatter_err,
        "dirty_t3_p50": round(float(np.percentile(dirty_fracs, 50)), 4),
        "dirty_t3_p90": round(float(np.percentile(dirty_fracs, 90)), 4),
        "halo1_t3_p50": round(float(np.percentile(halo1_fracs, 50)), 4),
        "xml_2hop_cases_ok": len(xml_cases),
    }


def _run_dirty_vit_block_variants(
    visual: Any,
    pixel_values: Any,
    grid_thw: Any,
    prev_cache: dict[str, Any] | None,
    dirty_tile_coords: list[tuple[int, int]],
    mode: str,
    halo: int = 0,
) -> tuple[Any, dict[str, Any]]:
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb_vision,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    merge_size = int(visual.spatial_merge_size)
    tiles_h = int(grid_thw[0, 1].item()) // merge_size
    tiles_w = int(grid_thw[0, 2].item()) // merge_size
    device = pixel_values.device
    dtype = next(visual.parameters()).dtype
    pv = pixel_values.to(device=device, dtype=dtype)

    if prev_cache is None or mode == "full" or not dirty_tile_coords:
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size,
            kwargs={},
        )
        position_ids = get_vision_position_ids(grid_thw, visual.spatial_merge_size, kwargs={})
        hidden = visual.patch_embed(pv)
        pos_embeds = (visual.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden = hidden + pos_embeds.to(dtype=dtype)
        position_embeddings = visual.rotary_emb(hidden, position_ids)
        seq_len = hidden.shape[0]
        layer_kv: list[tuple[Any, Any]] = []
        cos, sin = position_embeddings
        for blk in visual.blocks:
            normed = blk.norm1(hidden)
            qkv = blk.attn.qkv(normed).reshape(seq_len, 3, blk.attn.num_heads, -1).permute(1, 0, 2, 3)
            q, k, v = qkv.unbind(dim=0)
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            if mode == "dirty_kv":
                layer_kv.append((k.detach(), v.detach()))
            attn_out = _sdpa_unbatched(q, k, v)
            hidden = hidden + blk.attn.proj(attn_out.reshape(seq_len, -1).contiguous())
            hidden = hidden + blk.mlp(blk.norm2(hidden))
        merged = visual.merger(hidden)
        cache = {
            "pos_embeds": pos_embeds.detach(),
            "position_embeddings": (cos.detach(), sin.detach()),
            "merged": merged.detach(),
            "layer_kv": layer_kv,
        }
        return merged, cache

    expanded = expand_tile_halo(dirty_tile_coords, tiles_h, tiles_w, halo=halo)
    patch_idx = torch.tensor(tile_coords_to_patch_indices(expanded, tiles_w, merge_size), device=device, dtype=torch.long)
    tile_idx = torch.tensor([ty * tiles_w + tx for ty, tx in expanded], device=device, dtype=torch.long)

    pos_embeds_sub = prev_cache["pos_embeds"][patch_idx]
    cos_all, sin_all = prev_cache["position_embeddings"]
    cos_sub, sin_sub = cos_all[patch_idx], sin_all[patch_idx]
    hidden_sub = visual.patch_embed(pv[patch_idx]) + pos_embeds_sub.to(dtype=dtype)
    sub_len = hidden_sub.shape[0]

    if mode == "dirty_splice":
        for blk in visual.blocks:
            normed = blk.norm1(hidden_sub)
            qkv = blk.attn.qkv(normed).reshape(sub_len, 3, blk.attn.num_heads, -1).permute(1, 0, 2, 3)
            q_sub, k_sub, v_sub = qkv.unbind(dim=0)
            q_sub, k_sub = apply_rotary_pos_emb_vision(q_sub, k_sub, cos_sub, sin_sub)
            attn_out = _sdpa_unbatched(q_sub, k_sub, v_sub)
            hidden_sub = hidden_sub + blk.attn.proj(attn_out.reshape(sub_len, -1).contiguous())
            hidden_sub = hidden_sub + blk.mlp(blk.norm2(hidden_sub))
        merged_sub = visual.merger(hidden_sub)
        merged_out = prev_cache["merged"].clone()
        merged_out[tile_idx] = merged_sub
        new_cache = dict(prev_cache)
        new_cache["merged"] = merged_out.detach()
        return merged_out, new_cache

    if mode == "dirty_kv":
        new_layer_kv: list[tuple[Any, Any]] = []
        for l_idx, blk in enumerate(visual.blocks):
            normed = blk.norm1(hidden_sub)
            qkv = blk.attn.qkv(normed).reshape(sub_len, 3, blk.attn.num_heads, -1).permute(1, 0, 2, 3)
            q_sub, k_sub, v_sub = qkv.unbind(dim=0)
            q_sub, k_sub = apply_rotary_pos_emb_vision(q_sub, k_sub, cos_sub, sin_sub)
            k_full = prev_cache["layer_kv"][l_idx][0].clone()
            v_full = prev_cache["layer_kv"][l_idx][1].clone()
            k_full[patch_idx] = k_sub
            v_full[patch_idx] = v_sub
            new_layer_kv.append((k_full.detach(), v_full.detach()))
            attn_out = _sdpa_unbatched(q_sub, k_full, v_full)
            hidden_sub = hidden_sub + blk.attn.proj(attn_out.reshape(sub_len, -1).contiguous())
            hidden_sub = hidden_sub + blk.mlp(blk.norm2(hidden_sub))
        merged_sub = visual.merger(hidden_sub)
        merged_out = prev_cache["merged"].clone()
        merged_out[tile_idx] = merged_sub
        new_cache = dict(prev_cache)
        new_cache["merged"] = merged_out.detach()
        new_cache["layer_kv"] = new_layer_kv
        return merged_out, new_cache

    raise ValueError(f"Unknown dirty ViT mode: {mode}")


def _sdpa_unbatched(q: Any, k: Any, v: Any) -> Any:
    import torch.nn.functional as F

    q4 = q.transpose(0, 1).unsqueeze(0)
    k4 = k.transpose(0, 1).unsqueeze(0)
    v4 = v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False)
    return out.squeeze(0).transpose(0, 1).contiguous()


def _load_qwen35_visual_only(model_id: str) -> Any:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    vision_cls = None
    for mod_path, cls_name in (
        ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5VisionModel"),
        ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeVisionModel"),
        ("transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLVisionModel"),
    ):
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            vision_cls = getattr(mod, cls_name, None)
            if vision_cls is not None:
                break
        except Exception:
            continue

    if vision_cls is not None:
        index_path = hf_hub_download(model_id, "model.safetensors.index.json")
        weight_map = json.loads(Path(index_path).read_text())["weight_map"]
        prefixes = ("model.visual.", "visual.")
        vis_keys = {k: v for k, v in weight_map.items() if k.startswith(prefixes)}
        if vis_keys:
            visual = vision_cls(cfg.vision_config).to(dtype=torch.bfloat16)
            state: dict[str, Any] = {}
            for shard in sorted(set(vis_keys.values())):
                shard_path = hf_hub_download(model_id, shard)
                raw = load_file(shard_path)
                for k in vis_keys:
                    if vis_keys[k] == shard and k in raw:
                        stripped = k.removeprefix("model.visual.").removeprefix("visual.")
                        state[stripped] = raw[k].to(dtype=torch.bfloat16)
            missing, unexpected = visual.load_state_dict(state, strict=False)
            if not missing and not unexpected:
                return visual.cuda().eval()

    full_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    visual = full_model.model.visual if hasattr(full_model, "model") and hasattr(full_model.model, "visual") else full_model.visual
    return visual.eval()


def run_vit_split(
    model_id: str,
    frames_dir: Path,
    limit: int,
    halo: int,
    save_embeds_dir: Path | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoProcessor

    seq = load_sequence(frames_dir, limit)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    ip = processor.image_processor
    mean = tuple(float(x) for x in ip.image_mean)
    std = tuple(float(x) for x in ip.image_std)
    patch_size = int(getattr(ip, "patch_size", 16))
    merge_size = int(getattr(ip, "merge_size", 2))
    temporal = int(getattr(ip, "temporal_patch_size", 2))

    pil_img = Image.fromarray(pad_to_tile(seq[0][1], patch_size * merge_size))
    hf_out = ip(images=[pil_img], return_tensors="pt")
    ours_np, ours_grid = patchify_rgb_numpy(seq[0][1], mean, std, patch_size, merge_size, temporal)
    hf_pv = hf_out["pixel_values"].float().numpy()
    patchify_parity_err = float(np.max(np.abs(hf_pv - ours_np))) if hf_pv.shape == ours_np.shape else -1.0

    t_hf_list: list[float] = []
    t_scatter_list: list[float] = []
    prev_rgb = seq[0][1]
    prev_patches = ours_np
    tiles_w = ours_grid[2] // merge_size
    for _, rgb in seq[1:]:
        p_img = Image.fromarray(pad_to_tile(rgb, patch_size * merge_size))
        t0 = time.perf_counter()
        _ = ip(images=[p_img], return_tensors="pt")
        t_hf_list.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        coords, tiles_rgb, _ = compute_dirty_tiles(prev_rgb, rgb, tile_size=patch_size * merge_size)
        prev_patches = scatter_dirty_tiles_numpy(prev_patches, tiles_w, coords, tiles_rgb, mean, std, patch_size, merge_size, temporal)
        t_scatter_list.append((time.perf_counter() - t1) * 1000.0)
        prev_rgb = rgb

    visual = _load_qwen35_visual_only(model_id)
    device = next(visual.parameters()).device

    grid_t = torch.tensor([list(ours_grid)], device=device, dtype=torch.long)
    modes = ["full", "dirty_splice", "dirty_kv"]
    mode_ms: dict[str, list[float]] = {m: [] for m in modes}
    mode_cos: dict[str, list[float]] = {"dirty_splice": [], "dirty_kv": []}
    caches: dict[str, dict[str, Any] | None] = {m: None for m in modes}

    saved_payloads: list[dict[str, Any]] = []
    with torch.inference_mode():
        pv0 = torch.from_numpy(ours_np).to(device=device)
        outs0: dict[str, Any] = {}
        for m in modes:
            emb0, caches[m] = _run_dirty_vit_block_variants(visual, pv0, grid_t, None, [], m, halo=halo)
            outs0[m] = emb0
        torch.cuda.synchronize()
        if save_embeds_dir is not None:
            saved_payloads.append(
                {
                    "name": seq[0][0],
                    "grid_thw": grid_t.cpu(),
                    "full": outs0["full"].cpu(),
                    "dirty_splice": outs0["dirty_splice"].cpu(),
                    "dirty_kv": outs0["dirty_kv"].cpu(),
                }
            )

        prev_rgb = seq[0][1]
        for fname, rgb in seq[1:]:
            coords, _, _ = compute_dirty_tiles(prev_rgb, rgb, tile_size=patch_size * merge_size, mean_threshold=3.0)
            pv_np, _ = patchify_rgb_numpy(rgb, mean, std, patch_size, merge_size, temporal)
            pv = torch.from_numpy(pv_np).to(device=device)
            outs: dict[str, Any] = {}
            for m in modes:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                emb, caches[m] = _run_dirty_vit_block_variants(visual, pv, grid_t, caches[m], coords, m, halo=halo)
                torch.cuda.synchronize()
                mode_ms[m].append((time.perf_counter() - t0) * 1000.0)
                outs[m] = emb
            ref = outs["full"].float()
            for m in ("dirty_splice", "dirty_kv"):
                cos = torch.nn.functional.cosine_similarity(ref, outs[m].float(), dim=-1).mean().item()
                mode_cos[m].append(cos)
            if save_embeds_dir is not None:
                saved_payloads.append(
                    {
                        "name": fname,
                        "grid_thw": grid_t.cpu(),
                        "full": outs["full"].cpu(),
                        "dirty_splice": outs["dirty_splice"].cpu(),
                        "dirty_kv": outs["dirty_kv"].cpu(),
                    }
                )
            prev_rgb = rgb

    if save_embeds_dir is not None:
        save_embeds_dir.mkdir(parents=True, exist_ok=True)
        torch.save(saved_payloads, save_embeds_dir / "embeds.pt")

    return {
        "model": model_id,
        "frames": len(seq),
        "grid_thw": list(ours_grid),
        "halo": halo,
        "hf_patchify_parity_max_err": patchify_parity_err,
        "hf_cpu_preprocess_p50_ms": round(float(np.percentile(t_hf_list, 50)), 2),
        "dirty_scatter_preprocess_p50_ms": round(float(np.percentile(t_scatter_list, 50)), 2),
        "vit_full_p50_ms": round(float(np.percentile(mode_ms["full"], 50)), 2),
        "vit_dirty_splice_p50_ms": round(float(np.percentile(mode_ms["dirty_splice"], 50)), 2),
        "vit_dirty_kv_p50_ms": round(float(np.percentile(mode_ms["dirty_kv"], 50)), 2),
        "cos_dirty_splice_mean": round(float(np.mean(mode_cos["dirty_splice"])), 5),
        "cos_dirty_kv_mean": round(float(np.mean(mode_cos["dirty_kv"])), 5),
    }


def run_dirty_vit_vllm(
    model_id: str,
    frames_dir: Path,
    embeds_file: Path,
    limit: int,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    seq = load_sequence(frames_dir, limit)
    payloads = torch.load(embeds_file, weights_only=False)[: len(seq)]
    h, w, _ = seq[0][1].shape
    sys_prompt = build_system_prompt("compact", "browser")
    instruction = "Click the white and blue target circle on the Aim Trainer immediately."
    prompt = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        f"Task: {instruction}\nEmit one compact action.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    llm = LLM(
        model=model_id,
        enable_mm_embeds=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 1},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=24)

    def _run_one(mm_image: Any) -> tuple[ActionResult, float]:
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt": prompt, "multi_modal_data": {"image": mm_image}}], sp, use_tqdm=False)
        ms = (time.perf_counter() - t0) * 1000.0
        txt = outs[0].outputs[0].text
        res = parse_compact_action(txt, w, h, 0) or ActionResult(frame_id=0, action="wait")
        return res, ms

    _run_one(Image.fromarray(pad_to_tile(seq[0][1], 32)))
    _run_one({"image_embeds": payloads[0]["full"], "image_grid_thw": payloads[0]["grid_thw"]})

    modes = ("pil_full", "embeds_full", "embeds_dirty_splice", "embeds_dirty_kv")
    timings: dict[str, list[float]] = {m: [] for m in modes}
    px_errs: dict[str, list[float]] = {m: [] for m in modes}

    for (_, rgb), pl in zip(seq, payloads):
        ref, t_pil = _run_one(Image.fromarray(pad_to_tile(rgb, 32)))
        timings["pil_full"].append(t_pil)
        px_errs["pil_full"].append(0.0)
        for m, key in (
            ("embeds_full", "full"),
            ("embeds_dirty_splice", "dirty_splice"),
            ("embeds_dirty_kv", "dirty_kv"),
        ):
            res, ms = _run_one({"image_embeds": pl[key], "image_grid_thw": pl["grid_thw"]})
            err = float(np.hypot(res.x - ref.x, res.y - ref.y)) if res.action == ref.action else 999.0
            timings[m].append(ms)
            px_errs[m].append(err)

    return {
        "model": model_id,
        "frames": len(seq),
        "modes": {
            m: {
                "e2e_p50_ms": round(float(np.percentile(timings[m], 50)), 2),
                "px_err_p50": round(float(np.percentile(px_errs[m], 50)), 2),
                "px_err_max": round(float(np.max(px_errs[m])), 2),
                "within_15px_rate": round(sum(1 for e in px_errs[m] if e <= 15.0) / max(1, len(px_errs[m])), 3),
                "within_35px_rate": round(sum(1 for e in px_errs[m] if e <= 35.0) / max(1, len(px_errs[m])), 3),
            }
            for m in modes
        },
    }


def _stream_completion(
    client: httpx.Client,
    endpoint: str,
    payload: dict[str, Any],
) -> tuple[str, float, float, int]:
    t0 = time.perf_counter()
    first_tok: float | None = None
    parts: list[str] = []
    comp_toks = 0
    with client.stream("POST", endpoint, json=payload) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            chunk = json.loads(raw)
            usage = chunk.get("usage")
            if usage:
                comp_toks = int(usage.get("completion_tokens", comp_toks))
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            txt = ""
            if "delta" in ch:
                delta = ch["delta"] or {}
                txt = delta.get("content") or ""
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if fn.get("arguments"):
                        txt += str(fn["arguments"])
            elif "text" in ch:
                txt = ch.get("text") or ""
            if txt and first_tok is None:
                first_tok = time.perf_counter()
            if txt:
                parts.append(txt)
    t_end = time.perf_counter()
    ttft_ms = ((first_tok - t0) * 1000.0) if first_tok is not None else ((t_end - t0) * 1000.0)
    dec_ms = max(0.0, (t_end - t0) * 1000.0 - ttft_ms)
    return "".join(parts), ttft_ms, dec_ms, comp_toks


def run_xml_jump_bench(base_url: str, model_id: str, frames_dir: Path, limit: int) -> dict[str, Any]:
    seq = load_sequence(frames_dir, limit)
    h, w, _ = seq[0][1].shape
    sys_tool = build_system_prompt("tool", "browser")
    sys_compact = build_system_prompt("compact", "browser")
    instruction = "Click the white and blue target circle on the Aim Trainer immediately."
    client = httpx.Client(base_url=base_url.rstrip("/"), headers={"Authorization": "Bearer EMPTY"}, timeout=60.0)

    def _run_stock_tool(img_url: str) -> tuple[ActionResult, float, float]:
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_tool},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": f"Task: {instruction}"}]},
            ],
            "tools": [COMPUTER_USE_TOOL],
            "max_tokens": 96,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        txt, ttft, dec, _ = _stream_completion(client, "/v1/chat/completions", payload)
        args = None
        try:
            args = json.loads(txt)
        except json.JSONDecodeError:
            args = parse_xml_tool_call(txt)
        res = parse_action_args(args, w, h, 0) if isinstance(args, dict) else ActionResult(frame_id=0, action="wait")
        return res, ttft, dec

    def _run_prefix_stop(img_url: str) -> tuple[ActionResult, float, float]:
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_tool},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": f"Task: {instruction}"}]},
                {"role": "assistant", "content": XML_PREFILL_NO_NL},
            ],
            "tools": [COMPUTER_USE_TOOL],
            "continue_final_message": True,
            "add_generation_prompt": False,
            "stop": ["]", "</function>"],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        txt, ttft, dec, _ = _stream_completion(client, "/v1/chat/completions", payload)
        full_xml = f"{XML_PREFILL_NO_NL}{txt}"
        if "<parameter=coordinate>" in full_xml and not full_xml.rstrip().endswith("]"):
            full_xml += "]"
        if "</tool_call>" not in full_xml:
            full_xml += XML_CLOSING_SUFFIX
        args = parse_xml_tool_call(full_xml)
        res = parse_action_args(args, w, h, 0) if isinstance(args, dict) else ActionResult(frame_id=0, action="wait")
        return res, ttft, dec

    def _run_2hop(img_url: str) -> tuple[ActionResult, float, float]:
        t0 = time.perf_counter()
        base_msgs = [
            {"role": "system", "content": sys_tool},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": f"Task: {instruction}"}]},
        ]
        p1 = {
            "model": model_id,
            "messages": [*base_msgs, {"role": "assistant", "content": XML_PREFILL_NO_NL}],
            "tools": [COMPUTER_USE_TOOL],
            "continue_final_message": True,
            "add_generation_prompt": False,
            "stop": ["</parameter>"],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        act_name, ttft1, _, _ = _stream_completion(client, "/v1/chat/completions", p1)
        clean_act = act_name.strip()
        tpl = XML_PARAM_TEMPLATES.get(clean_act, ("", "", []))
        param_body = ""
        if tpl[0]:
            p2 = {
                "model": model_id,
                "messages": [*base_msgs, {"role": "assistant", "content": f"{XML_ACTION_PREFIX}{clean_act}{tpl[0]}"}],
                "tools": [COMPUTER_USE_TOOL],
                "continue_final_message": True,
                "add_generation_prompt": False,
                "stop": tpl[2],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            param_body, _, _, _ = _stream_completion(client, "/v1/chat/completions", p2)
        total_ms = (time.perf_counter() - t0) * 1000.0
        xml = reconstruct_xml_from_2hop(clean_act, param_body)
        args = parse_xml_tool_call(xml)
        res = parse_action_args(args, w, h, 0) if isinstance(args, dict) else ActionResult(frame_id=0, action="wait")
        return res, ttft1, max(0.0, total_ms - ttft1)

    def _run_compact(img_url: str) -> tuple[ActionResult, float, float]:
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_compact},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": f"Task: {instruction}"}]},
            ],
            "structured_outputs": {"regex": COMPACT_ACTION_REGEX},
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        txt, ttft, dec, _ = _stream_completion(client, "/v1/chat/completions", payload)
        res = parse_compact_action(txt, w, h, 0) or ActionResult(frame_id=0, action="wait")
        return res, ttft, dec

    runners = {
        "tool_stock": _run_stock_tool,
        "tool_prefix_stop": _run_prefix_stop,
        "tool_2hop_jump": _run_2hop,
        "compact": _run_compact,
    }
    stats: dict[str, dict[str, list[float]]] = {k: {"ttft": [], "dec": [], "tot": [], "px_err": []} for k in runners}

    try:
        img0 = encode_jpeg_data_url(seq[0][1], 90)
        for fn in runners.values():
            fn(img0)
        for f_idx, (_, rgb) in enumerate(seq):
            def _nonce_img(m_id: int) -> str:
                arr = rgb.copy()
                arr[:8, :8, 0] = (m_id * 59 + f_idx * 17) % 256
                arr[:8, :8, 1] = (m_id * 113 + f_idx * 31) % 256
                arr[:8, :8, 2] = (m_id * 197 + f_idx * 47) % 256
                return encode_jpeg_data_url(arr, 90)

            ref_res, ref_ttft, ref_dec = _run_stock_tool(_nonce_img(0))
            stats["tool_stock"]["ttft"].append(ref_ttft)
            stats["tool_stock"]["dec"].append(ref_dec)
            stats["tool_stock"]["tot"].append(ref_ttft + ref_dec)
            stats["tool_stock"]["px_err"].append(0.0)
            for m_id, name in enumerate(("tool_prefix_stop", "tool_2hop_jump", "compact"), start=1):
                res, ttft, dec = runners[name](_nonce_img(m_id))
                err = float(np.hypot(res.x - ref_res.x, res.y - ref_res.y)) if res.action == ref_res.action else 999.0
                stats[name]["ttft"].append(ttft)
                stats[name]["dec"].append(dec)
                stats[name]["tot"].append(ttft + dec)
                stats[name]["px_err"].append(err)
    finally:
        client.close()

    summary: dict[str, Any] = {"model": model_id, "frames": len(seq), "modes": {}}
    for name, d in stats.items():
        summary["modes"][name] = {
            "ttft_p50_ms": round(float(np.percentile(d["ttft"], 50)), 2),
            "dec_p50_ms": round(float(np.percentile(d["dec"], 50)), 2),
            "total_p50_ms": round(float(np.percentile(d["tot"], 50)), 2),
            "px_err_p50": round(float(np.percentile(d["px_err"], 50)), 2),
            "px_err_max": round(float(np.max(d["px_err"])), 2),
            "exact_match_rate": round(sum(1 for e in d["px_err"] if e <= 5.0) / max(1, len(d["px_err"])), 3),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dry = sub.add_parser("dry-check")
    p_dry.add_argument("--frames-dir", type=Path, required=True)
    p_dry.add_argument("--limit", type=int, default=20)

    p_vit = sub.add_parser("vit-split")
    p_vit.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    p_vit.add_argument("--frames-dir", type=Path, required=True)
    p_vit.add_argument("--limit", type=int, default=15)
    p_vit.add_argument("--halo", type=int, default=0)
    p_vit.add_argument("--save-embeds-dir", type=Path, default=None)
    p_vit.add_argument("--out", type=Path, default=None)

    p_dv = sub.add_parser("dirty-vit")
    p_dv.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    p_dv.add_argument("--frames-dir", type=Path, required=True)
    p_dv.add_argument("--embeds-file", type=Path, required=True)
    p_dv.add_argument("--limit", type=int, default=15)
    p_dv.add_argument("--out", type=Path, default=None)

    p_xml = sub.add_parser("xml-jump")
    p_xml.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_xml.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    p_xml.add_argument("--frames-dir", type=Path, required=True)
    p_xml.add_argument("--limit", type=int, default=15)
    p_xml.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "dry-check":
        res = run_dry_check(args.frames_dir, args.limit)
    elif args.cmd == "vit-split":
        res = run_vit_split(args.model, args.frames_dir, args.limit, args.halo, args.save_embeds_dir)
    elif args.cmd == "dirty-vit":
        res = run_dirty_vit_vllm(args.model, args.frames_dir, args.embeds_file, args.limit)
    else:
        res = run_xml_jump_bench(args.base_url, args.model, args.frames_dir, args.limit)

    text = json.dumps(res, indent=2)
    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
