"""Empirical zero-retrain test on stock nvidia/Qwen3.8-27B-NVFP4:
1. Clean P-frame crop grounding sweep (min_crop_px=64/256/384/512, 2x upscale, isolated single-crop)
   WITHOUT conflicting global bounds in prompt.
2. Zero-shot compliance on all 12+env orthogonal compact verbs + unseen brand-new verb.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pineapple.backend import build_system_prompt, parse_compact_action
from pineapple.engine import EngineConfig, InProcVLLMBackend
from pineapple.pframe import build_pframe_regions


def _load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _make_sample(seed: int, bg_rgb: np.ndarray | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    w, h = 1280, 720
    if bg_rgb is not None:
        base = Image.fromarray(bg_rgb.copy())
    else:
        base = Image.new("RGB", (w, h), (244, 246, 250))
        d0 = ImageDraw.Draw(base)
        d0.rectangle([0, 0, w, 52], fill=(24, 30, 44))
        d0.text((20, 16), "Workspace Dashboard", fill=(255, 255, 255), font=_load_font(18))
        for i in range(5):
            y = 90 + i * 110
            d0.rounded_rectangle([40, y, w - 40, y + 84], radius=10, fill=(255, 255, 255), outline=(218, 224, 232))
            d0.text((64, y + 28), f"Item Row #{i + 1} - Status: Ready", fill=(55, 65, 81), font=_load_font(16))

    cur = base.copy()
    d = ImageDraw.Draw(cur)
    archetype = ("modal_button", "dropdown_option", "right_toast", "multi_region")[seed % 4]

    if archetype == "modal_button":
        mx = rng.randint(120, 820)
        my = rng.randint(120, 420)
        mw, mh = 320, 170
        d.rounded_rectangle([mx, my, mx + mw, my + mh], radius=12, fill=(255, 255, 255), outline=(59, 130, 246), width=3)
        d.text((mx + 20, my + 20), "Confirm Action", fill=(17, 24, 39), font=_load_font(18))
        bx0, by0, bx1, by1 = mx + 170, my + 108, mx + 298, my + 148
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(22, 163, 74))
        d.text((bx0 + 20, by0 + 11), "Deploy Now", fill=(255, 255, 255), font=_load_font(15))
        label = "Deploy Now"
    elif archetype == "dropdown_option":
        dx = rng.randint(80, 960)
        dy = rng.randint(80, 360)
        dw, row_h = 220, 36
        opts = ["Backlog", "Todo", "In Progress", "In Review", "Done"]
        pick = rng.randint(0, len(opts) - 1)
        d.rounded_rectangle([dx, dy, dx + dw, dy + row_h * len(opts) + 12], radius=8, fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        for i, name in enumerate(opts):
            ry0 = dy + 6 + i * row_h
            if i == pick:
                d.rectangle([dx + 6, ry0 + 2, dx + dw - 6, ry0 + row_h - 2], fill=(239, 246, 255))
            d.text((dx + 18, ry0 + 9), name, fill=(15, 23, 42), font=_load_font(15))
        bx0, by0, bx1, by1 = dx + 6, dy + 6 + pick * row_h, dx + dw - 6, dy + 6 + (pick + 1) * row_h
        label = opts[pick]
    elif archetype == "right_toast":
        tx = rng.randint(760, 980)
        ty = rng.randint(80, 520)
        d.rounded_rectangle([tx, ty, tx + 260, ty + 110], radius=10, fill=(30, 41, 59), outline=(56, 189, 248), width=2)
        d.text((tx + 16, ty + 16), "Update Ready", fill=(248, 250, 252), font=_load_font(16))
        bx0, by0, bx1, by1 = tx + 130, ty + 58, tx + 244, ty + 94
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=(234, 88, 12))
        d.text((bx0 + 18, by0 + 9), "Restart", fill=(255, 255, 255), font=_load_font(15))
        label = "Restart"
    else:
        # Two dirty regions: distracting badge top-left, target button bottom-right
        d.rounded_rectangle([40, 68, 210, 118], radius=8, fill=(254, 243, 199), outline=(217, 119, 6), width=2)
        d.text((54, 84), "Synced 12:04", fill=(146, 64, 14), font=_load_font(14))
        cx = rng.randint(740, 960)
        cy = rng.randint(420, 560)
        d.rounded_rectangle([cx, cy, cx + 240, cy + 116], radius=10, fill=(255, 255, 255), outline=(100, 116, 139), width=2)
        bx0, by0, bx1, by1 = cx + 24, cy + 56, cx + 216, cy + 96
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(37, 99, 235))
        d.text((bx0 + 44, by0 + 10), "Checkout", fill=(255, 255, 255), font=_load_font(16))
        label = "Checkout"

    return {
        "seed": seed,
        "archetype": archetype,
        "rgb0": np.asarray(base, dtype=np.uint8),
        "rgb1": np.asarray(cur, dtype=np.uint8),
        "box": (bx0, by0, bx1, by1),
        "gt": ((bx0 + bx1) / 2.0, (by0 + by1) / 2.0),
        "label": label,
    }


async def _gen(be: InProcVLLMBackend, messages: list[dict[str, Any]], images: list[Image.Image], max_tokens: int = 32) -> tuple[str, int, float]:
    tok = be._ensure_tokenizer()
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt += "\n</think>\n"
    params = be._sampling_cls(temperature=0.0, max_tokens=max_tokens, stop=["\n"])
    inp: dict[str, Any] = {"prompt": prompt, "multi_modal_data": {"image": images}}
    if be.config.use_mm_uuids:
        inp["multi_modal_uuids"] = {"image": [uuid.uuid4().hex for _ in images]}
    t0 = time.perf_counter()
    final = None
    async for out in be._engine.generate(inp, params, request_id=f"zre_{uuid.uuid4().hex[:10]}"):
        final = out
    ms = (time.perf_counter() - t0) * 1000.0
    text = final.outputs[0].text.strip() if final and final.outputs else ""
    ptoks = len(final.prompt_token_ids) if final and final.prompt_token_ids else 0
    return text, ptoks, ms


async def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    real_bgs: list[np.ndarray] = []
    if args.frames_dir and Path(args.frames_dir).exists():
        for p in sorted(Path(args.frames_dir).glob("step_*.png"))[:16]:
            im = Image.open(p).convert("RGB").resize((1280, 720))
            real_bgs.append(np.asarray(im, dtype=np.uint8))

    samples = [_make_sample(1000 + i) for i in range(24)]
    for i, bg in enumerate(real_bgs[:16]):
        samples.append(_make_sample(2000 + i, bg_rgb=bg))

    cfg = EngineConfig(
        model=args.model,
        max_model_len=32768,
        kv_cache_dtype="fp8",
        gpu_memory_utilization=0.90,
        spec_mode="dflash2",
        prefix_match_unit=64,
        use_mm_uuids=True,
        disable_video_modality=True,
        prefix_caching_hash_algo="sha256",
        mm_tensor_ipc="torch_shm",
        cudagraph_mm_encoder=True,
        max_prefill_cudagraph_capture_tokens=2048,
        dflash_attention_backend="FLASH_ATTN",
        dflash_kv_cache_dtype="auto",
    )
    be = InProcVLLMBackend(cfg)
    sys_full = build_system_prompt("compact", "browser", pframe_mode="off")
    sys_pframe = build_system_prompt("compact", "browser", pframe_mode="multiregion")

    configs = [
        ("full_frame", {"mode": "full"}),
        ("crop_min64_nobounds", {"mode": "pframe", "min_crop_px": 64, "upscale": 1.0, "bounds": False}),
        ("crop_min256_nobounds", {"mode": "pframe", "min_crop_px": 256, "upscale": 1.0, "bounds": False}),
        ("crop_min384_nobounds", {"mode": "pframe", "min_crop_px": 384, "upscale": 1.0, "bounds": False}),
        ("crop_min512_nobounds", {"mode": "pframe", "min_crop_px": 512, "upscale": 1.0, "bounds": False}),
        ("crop_min256_up2x", {"mode": "pframe", "min_crop_px": 256, "upscale": 2.0, "bounds": False}),
        ("isolated_crop_min384", {"mode": "isolated", "min_crop_px": 384, "upscale": 1.0}),
    ]

    results: dict[str, Any] = {"model": args.model, "n_samples": len(samples), "arms": {}, "verbs": {}}
    for arm_name, spec in configs:
        errs: list[float] = []
        box_hits = 0
        valid = 0
        lat_ms: list[float] = []
        ptoks: list[int] = []
        raw_samples: list[dict[str, Any]] = []

        for s in samples:
            img0 = Image.fromarray(s["rgb0"])
            img1 = Image.fromarray(s["rgb1"])
            gx, gy = s["gt"]
            bx0, by0, bx1, by1 = s["box"]

            if spec["mode"] == "full":
                msgs = [
                    {"role": "system", "content": sys_full},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: Click the '{s['label']}' button."}]},
                    {"role": "assistant", "content": "wait()"},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Next frame. Click '{s['label']}'."}]},
                ]
                imgs = [img0, img1]
                regions = []
            elif spec["mode"] == "isolated":
                regions, _ = build_pframe_regions(s["rgb0"], s["rgb1"], min_crop_px=spec["min_crop_px"])
                target_reg = next((r for r in regions if r.contains_px(int(gx), int(gy))), regions[0])
                crop = target_reg.crop_from(s["rgb1"], upscale=spec["upscale"])
                msgs = [
                    {"role": "system", "content": sys_full},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: Click '{s['label']}' in this image using 0..1000 coordinates."}]},
                ]
                imgs = [crop]
                regions = [target_reg]
            else:
                regions, _ = build_pframe_regions(s["rgb0"], s["rgb1"], min_crop_px=spec["min_crop_px"])
                crops = [r.crop_from(s["rgb1"], upscale=spec["upscale"]) for r in regions]
                u_content: list[dict[str, Any]] = []
                for r in regions:
                    u_content.append({"type": "text", "text": r.tag(include_bounds=spec["bounds"])})
                    u_content.append({"type": "image"})
                u_content.append({"type": "text", "text": f"Changed region(s) shown. Click '{s['label']}' using click(@r:x,y) in that region's 0..1000 coordinates."})
                msgs = [
                    {"role": "system", "content": sys_pframe},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Task: Click the '{s['label']}' button."}]},
                    {"role": "assistant", "content": "wait()"},
                    {"role": "user", "content": u_content},
                ]
                imgs = [img0, *crops]

            raw, pt, ms = await _gen(be, msgs, imgs)
            lat_ms.append(ms)
            ptoks.append(pt)
            if spec["mode"] == "isolated":
                act = parse_compact_action(raw, 1280, 720, 1)
                if act is not None and act.action == "left_click":
                    r = regions[0]
                    px = r.x0 + (act.norm_x / 1000.0) * (r.x1 - r.x0)
                    py = r.y0 + (act.norm_y / 1000.0) * (r.y1 - r.y0)
                    valid += 1
                    err = math.hypot(px - gx, py - gy)
                    errs.append(err)
                    if bx0 <= px <= bx1 and by0 <= py <= by1:
                        box_hits += 1
            else:
                act = parse_compact_action(raw, 1280, 720, 1, regions=regions)
                if act is not None and act.action == "left_click":
                    valid += 1
                    err = math.hypot(act.x - gx, act.y - gy)
                    errs.append(err)
                    if bx0 <= act.x <= bx1 and by0 <= act.y <= by1:
                        box_hits += 1
            if len(raw_samples) < 5:
                raw_samples.append({"seed": s["seed"], "arch": s["archetype"], "raw": raw, "err": round(errs[-1], 1) if errs else None})

        summary = {
            "arm": arm_name,
            "valid": valid,
            "total": len(samples),
            "err_p50_px": round(statistics.median(errs), 1) if errs else None,
            "err_mean_px": round(statistics.mean(errs), 1) if errs else None,
            "pct_within_5px": round(100.0 * sum(e <= 5.0 for e in errs) / len(samples), 1),
            "pct_within_10px": round(100.0 * sum(e <= 10.0 for e in errs) / len(samples), 1),
            "box_hit_pct": round(100.0 * box_hits / len(samples), 1),
            "ptoks_p50": int(statistics.median(ptoks)),
            "lat_p50_ms": round(statistics.median(lat_ms), 1),
            "samples": raw_samples,
        }
        results["arms"][arm_name] = summary
        print(f"ZERO_RETRAIN[{arm_name}]: {json.dumps(summary)}", flush=True)

    # Part 2: Zero-shot compliance across all 12+env verbs + unseen new verb
    img_blank = Image.fromarray(samples[0]["rgb1"])
    verb_tests = [
        ("scroll_down", sys_full, "Scroll down 5 notches at the center of the page (500,500).", lambda a, r: a and a.action == "scroll" and a.scroll_dy < 0),
        ("scroll_up", sys_full, "Scroll up 5 notches at the center of the page (500,500).", lambda a, r: a and a.action == "scroll" and a.scroll_dy > 0),
        ("scroll_right", sys_full, "Scroll right 4 notches at (500,500).", lambda a, r: a and a.action == "scroll" and a.scroll_dx > 0),
        ("dbl_click", sys_full, "Double-click at (500,300).", lambda a, r: a and a.action == "double_click"),
        ("triple_click", sys_full, "Triple-click at (500,300) to select the whole line.", lambda a, r: a and a.action == "triple_click"),
        ("rclick", sys_full, "Right-click at (500,300) to open the context menu.", lambda a, r: a and a.action == "right_click"),
        ("hover", sys_full, "Hover over (500,300) without clicking.", lambda a, r: a and a.action == "hover"),
        ("drag", sys_full, "Drag the slider from (200,400) to (800,400).", lambda a, r: a and a.action == "drag" and a.end_x > a.x),
        ("type_enter_clear", sys_full, 'Clear the currently focused field, type "hello world", and press Enter.', lambda a, r: a and a.action == "type" and a.text == "hello world" and a.submit and a.replace),
        ("key_combo", sys_full, "Press keyboard shortcut ctrl+a.", lambda a, r: a and a.action == "key" and "ctrl" in a.key.lower()),
        ("goto", sys_full, "Navigate directly to https://example.com.", lambda a, r: a and a.action == "goto" and "example.com" in a.url),
        ("back", sys_full, "Go back to the previous page.", lambda a, r: a and a.action == "go_back"),
        ("wait", sys_full, "Wait 2 seconds for the chart to load.", lambda a, r: a and a.action == "wait" and a.wait_s >= 1.5),
        ("done_result", sys_full, 'Finish and return the extracted price "$19.99".', lambda a, r: a and a.done and a.status == "success" and "19.99" in a.result),
        ("fail_reason", sys_full, 'Report failure because "login captcha blocked access".', lambda a, r: a and a.done and a.status == "failure"),
        ("compound_chain", sys_full, 'In ONE line, click (500,260), type "alice", press Tab, then type "pw123" and press Enter.', lambda a, r: a and a.action == "left_click" and len(a.extra_actions) >= 2),
        ("unseen_verb", sys_full + '\nNew action added: mclick(p) middle-clicks point p.', "Middle-click at (400,300).", lambda a, r: "mclick(400,300)" in r.replace(" ", "")),
    ]
    v_pass = 0
    for name, sp, prompt_txt, check in verb_tests:
        msgs = [
            {"role": "system", "content": sp},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_txt}]},
        ]
        raw, _, _ = await _gen(be, msgs, [img_blank], max_tokens=48)
        act = parse_compact_action(raw, 1280, 720, 1)
        ok = bool(check(act, raw))
        v_pass += int(ok)
        results["verbs"][name] = {"ok": ok, "raw": raw}
    results["verb_pass_rate"] = f"{v_pass}/{len(verb_tests)}"
    print(f"ZERO_RETRAIN[verbs]: {v_pass}/{len(verb_tests)} -> {json.dumps(results['verbs'])}", flush=True)

    be.close_session("noop")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
    p.add_argument("--frames-dir", default="/root/pineapple/teacher-trajs/sauce_low_to_high/frames")
    p.add_argument("--out", default="")
    args = p.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
