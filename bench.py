from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image


ACTION_SYSTEM_PROMPT = (
    "You are a desktop GUI agent. Output one JSON action per screenshot: "
    '{"action": "left_click", "coordinate": [x, y]}.'
)


def load_rgb_frames(
    frames_dir: Path,
    max_steps: int,
    resize: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    files = sorted(
        p for p in frames_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )[:max_steps]
    if not files:
        raise ValueError(f"No images found in {frames_dir}")
    frames: list[np.ndarray] = []
    for path in files:
        img = Image.open(path).convert("RGB")
        if resize is not None and img.size != resize:
            img = img.resize(resize, Image.Resampling.BICUBIC)
        frames.append(np.asarray(img))
    return frames


def encode_worker_frame_urls(
    base_frames: list[np.ndarray],
    worker_id: int,
    jpeg_quality: int = 90,
) -> list[str]:
    urls: list[str] = []
    r = ((worker_id % 8) * 32 + 16) % 256
    g = (((worker_id // 8) % 8) * 32 + 16) % 256
    b = (((worker_id // 64) % 8) * 32 + 16) % 256
    for rgb in base_frames:
        stamped = rgb.copy()
        stamped[0:8, 0:8, 0] = r
        stamped[0:8, 0:8, 1] = g
        stamped[0:8, 0:8, 2] = b
        buf = BytesIO()
        Image.fromarray(stamped).save(buf, format="JPEG", quality=jpeg_quality)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        urls.append(f"data:image/jpeg;base64,{encoded}")
    return urls


def read_linux_cpu_ticks() -> tuple[int, int] | None:
    stat_path = Path("/proc/stat")
    if not stat_path.exists():
        return None
    first = stat_path.read_text().splitlines()[0].split()[1:]
    nums = [int(x) for x in first]
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
    return sum(nums), idle


def read_nvidia_smi() -> tuple[float, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    parts = out.splitlines()[0].split(",")
    return float(parts[0].strip()), float(parts[1].strip()) / 1024.0


class ResourceSampler:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.cpu_pcts: list[float] = []
        self.gpu_pcts: list[float] = []
        self.vram_gbs: list[float] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "cpu_util_p50": round(statistics.median(self.cpu_pcts), 1) if self.cpu_pcts else None,
            "cpu_util_max": round(max(self.cpu_pcts), 1) if self.cpu_pcts else None,
            "gpu_util_p50": round(statistics.median(self.gpu_pcts), 1) if self.gpu_pcts else None,
            "gpu_util_max": round(max(self.gpu_pcts), 1) if self.gpu_pcts else None,
            "vram_used_max_gb": round(max(self.vram_gbs), 2) if self.vram_gbs else None,
        }

    def _loop(self) -> None:
        prev_cpu = read_linux_cpu_ticks()
        while not self._stop.wait(self.interval_s):
            cur_cpu = read_linux_cpu_ticks()
            if prev_cpu is not None and cur_cpu is not None:
                dt = cur_cpu[0] - prev_cpu[0]
                di = cur_cpu[1] - prev_cpu[1]
                if dt > 0:
                    self.cpu_pcts.append(100.0 * (1.0 - di / dt))
            prev_cpu = cur_cpu
            gpu = read_nvidia_smi()
            if gpu is not None:
                self.gpu_pcts.append(gpu[0])
                self.vram_gbs.append(gpu[1])


def stream_turn(
    client: httpx.Client,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    thinking_mode: str,
) -> dict[str, Any]:
    s0 = time.perf_counter()
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_mode == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif thinking_mode == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload).encode("utf-8")
    serialize_ms = (time.perf_counter() - s0) * 1000.0

    t0 = time.perf_counter()
    first_token_at: float | None = None
    content_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0

    with client.stream(
        "POST",
        "/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            chunk = json.loads(raw)
            if "error" in chunk:
                raise RuntimeError(f"Server stream error: {chunk['error']}")
            usage = chunk.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                details = usage.get("prompt_tokens_details") or {}
                cached_tokens = int(details.get("cached_tokens", 0))
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or ""
            if (text or reasoning) and first_token_at is None:
                first_token_at = time.perf_counter()
            if text:
                content_parts.append(text)

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_token_at - t0) * 1000.0) if first_token_at is not None else total_ms
    decode_ms = max(0.0, total_ms - ttft_ms)
    return {
        "content": "".join(content_parts).strip() or '{"action":"wait"}',
        "serialize_ms": round(serialize_ms, 2),
        "payload_mb": round(len(body) / (1024.0 * 1024.0), 3),
        "ttft_ms": round(ttft_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
    }


def run_worker_session(
    worker_id: int,
    start_delay_s: float,
    deadline_monotonic: float | None,
    base_url: str,
    model: str,
    frame_urls: list[str],
    max_tokens: int,
    thinking_mode: str,
    keep_images: int,
    pause_ms: int,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    if start_delay_s > 0:
        time.sleep(start_delay_s)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{ACTION_SYSTEM_PROMPT} Session={worker_id}."}
    ]
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    timed_out = False
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120.0) as client:
        for step_idx, img_url in enumerate(frame_urls):
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                timed_out = True
                break
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": f"Step {step_idx}. Emit next GUI action JSON."},
                    ],
                }
            )
            if keep_images > 0:
                img_indices = [
                    i for i, m in enumerate(messages)
                    if m["role"] == "user" and isinstance(m["content"], list)
                ]
                for drop_i in img_indices[:-keep_images]:
                    text_only = [p for p in messages[drop_i]["content"] if p.get("type") == "text"]
                    messages[drop_i] = {"role": "user", "content": text_only}

            try:
                row = stream_turn(client, model, messages, max_tokens, thinking_mode)
            except Exception as exc:
                errors.append(f"w{worker_id}:s{step_idx}:{type(exc).__name__}:{exc}")
                break

            row["worker_id"] = worker_id
            row["step_idx"] = step_idx
            rows.append(row)
            messages.append({"role": "assistant", "content": row["content"]})
            if pause_ms > 0 and step_idx + 1 < len(frame_urls):
                if deadline_monotonic is not None and time.monotonic() + (pause_ms / 1000.0) >= deadline_monotonic:
                    timed_out = True
                    break
                time.sleep(pause_ms / 1000.0)
    return rows, errors, timed_out


def percentile(values: list[float], p: float) -> float:
    return round(float(np.percentile(values, p)), 2)


def parse_resize(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    w_str, h_str = raw.lower().split("x", 1)
    return int(w_str), int(h_str)


def run_server_profile(args: argparse.Namespace) -> dict[str, Any]:
    resize = parse_resize(args.resize)
    base_frames = load_rgb_frames(args.frames_dir, args.steps, resize=resize)
    h, w = base_frames[0].shape[:2]
    max_conc = max(args.concurrency)
    worker_urls = [encode_worker_frame_urls(base_frames, wid) for wid in range(max_conc)]
    runs: list[dict[str, Any]] = []

    for conc in args.concurrency:
        stagger_window_s = (args.pause_ms / 1000.0) if args.pause_ms > 0 else min(conc * 0.02, 0.5)
        deadline = (time.monotonic() + args.max_run_s) if args.max_run_s > 0 else None
        sampler = ResourceSampler(interval_s=0.5)
        sampler.start()
        w0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(
                    run_worker_session,
                    wid,
                    (wid / conc) * stagger_window_s if conc > 1 else 0.0,
                    deadline,
                    args.base_url,
                    args.model,
                    worker_urls[wid],
                    args.max_tokens,
                    args.thinking_mode,
                    args.keep_images,
                    args.pause_ms,
                )
                for wid in range(conc)
            ]
            all_rows: list[dict[str, Any]] = []
            all_errors: list[str] = []
            any_capped = False
            for f in futs:
                r, errs, capped = f.result()
                all_rows.extend(r)
                all_errors.extend(errs)
                any_capped = any_capped or capped
        wall_s = time.perf_counter() - w0
        hw = sampler.stop()

        if not all_rows:
            runs.append({"concurrency": conc, "errors": len(all_errors), "sample_errors": all_errors[:5]})
            print(f"[c={conc}] FAILED errors={len(all_errors)}", flush=True)
            break

        ttfts = [r["ttft_ms"] for r in all_rows]
        decs = [r["decode_ms"] for r in all_rows]
        sers = [r["serialize_ms"] for r in all_rows]
        turn0 = [r["ttft_ms"] for r in all_rows if r["step_idx"] == 0]
        last_step = max(r["step_idx"] for r in all_rows)
        turn_last = [r["ttft_ms"] for r in all_rows if r["step_idx"] == last_step]
        later = [r for r in all_rows if r["step_idx"] > 0 and r["prompt_tokens"] > 0]
        cache_ratios = [r["cached_tokens"] / r["prompt_tokens"] for r in later]
        total_out = sum(r["completion_tokens"] for r in all_rows)
        ttft_p50 = percentile(ttfts, 50)
        cache_mean = round(statistics.mean(cache_ratios), 4) if cache_ratios else 0.0

        runs.append(
            {
                "concurrency": conc,
                "completed_turns": len(all_rows),
                "expected_turns": conc * len(base_frames),
                "capped": any_capped,
                "max_step_reached": last_step,
                "errors": len(all_errors),
                "sample_errors": all_errors[:3],
                "wall_s": round(wall_s, 2),
                "turns_per_s": round(len(all_rows) / max(wall_s, 1e-6), 2),
                "agg_out_tps": round(total_out / max(wall_s, 1e-6), 1),
                "max_payload_mb": max(r["payload_mb"] for r in all_rows),
                "serialize_p50_ms": round(statistics.median(sers), 2),
                "ttft_p50_ms": ttft_p50,
                "ttft_p90_ms": percentile(ttfts, 90),
                "ttft_p95_ms": percentile(ttfts, 95),
                "ttft_max_ms": round(max(ttfts), 2),
                "turn0_ttft_p50_ms": round(statistics.median(turn0), 2) if turn0 else None,
                "last_turn_ttft_p50_ms": round(statistics.median(turn_last), 2) if turn_last else None,
                "decode_p50_ms": percentile(decs, 50),
                "decode_p90_ms": percentile(decs, 90),
                "cache_hit_mean": cache_mean,
                "cache_hit_min": round(min(cache_ratios), 4) if cache_ratios else 0.0,
                **hw,
                "per_turn_ttft_p50_ms": {
                    str(s): round(
                        statistics.median([r["ttft_ms"] for r in all_rows if r["step_idx"] == s]),
                        1,
                    )
                    for s in range(len(base_frames))
                    if any(r["step_idx"] == s for r in all_rows)
                },
            }
        )
        print(
            f"[c={conc}] turns={len(all_rows)}/{conc*len(base_frames)} capped={any_capped} "
            f"wall={wall_s:.1f}s ttft_p50={ttft_p50:.0f}ms ttft_p95={percentile(ttfts,95):.0f}ms "
            f"dec_p50={percentile(decs,50):.0f}ms cache={cache_mean:.3f} "
            f"gpu={hw['gpu_util_p50']}% cpu={hw['cpu_util_p50']}% errs={len(all_errors)}",
            flush=True,
        )

        if args.stop_ttft_ms > 0 and (ttft_p50 > args.stop_ttft_ms or any_capped):
            break

    return {
        "mode": "server",
        "model": args.model,
        "base_url": args.base_url,
        "resolution": f"{w}x{h}",
        "max_tokens": args.max_tokens,
        "thinking_mode": args.thinking_mode,
        "pause_ms": args.pause_ms,
        "keep_images": args.keep_images,
        "runs": runs,
    }


def summarize_torch_trace(trace_dir: Path) -> list[dict[str, Any]]:
    files = sorted(
        [*trace_dir.glob("*.trace.json.gz"), *trace_dir.glob("*.trace.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return []
    path = files[0]
    raw = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    events = json.loads(raw).get("traceEvents", [])
    totals_us: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for ev in events:
        if ev.get("cat") not in {"kernel", "gpu_memcpy", "gpu_memset"}:
            continue
        dur = float(ev.get("dur", 0.0))
        name = str(ev.get("name", "unknown"))[:90]
        totals_us[name] += dur
        counts[name] += 1
    total_all = sum(totals_us.values()) or 1.0
    ranked = sorted(totals_us.items(), key=lambda kv: -kv[1])[:20]
    return [
        {
            "kernel": name,
            "calls": counts[name],
            "total_ms": round(us / 1000.0, 2),
            "share_pct": round(100.0 * us / total_all, 1),
        }
        for name, us in ranked
    ]


def run_sglang_trace(args: argparse.Namespace) -> dict[str, Any]:
    resize = parse_resize(args.resize)
    frames = load_rgb_frames(args.frames_dir, 2, resize=resize)
    h, w = frames[0].shape[:2]
    urls = encode_worker_frame_urls(frames, worker_id=9999)
    admin_key = args.admin_key or os.environ.get("SGLANG_ADMIN_API_KEY", "")
    admin_headers = {"Content-Type": "application/json"}
    if admin_key:
        admin_headers["Authorization"] = f"Bearer {admin_key}"

    out_dir = args.trace_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=300.0) as client:
        warm_msgs = [
            {"role": "system", "content": ACTION_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": urls[0]}}, {"type": "text", "text": "Warmup."}]},
        ]
        stream_turn(client, args.model, warm_msgs, max_tokens=16, thinking_mode=args.thinking_mode)

        start_resp = client.post(
            "/start_profile",
            headers=admin_headers,
            json={"output_dir": str(out_dir), "activities": ["CPU", "GPU"]},
        )
        start_resp.raise_for_status()

        img_msgs = [
            {"role": "system", "content": f"{ACTION_SYSTEM_PROMPT} ColdImg={time.time_ns()}"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": urls[1]}}, {"type": "text", "text": "Emit action JSON."}]},
        ]
        img_row = stream_turn(client, args.model, img_msgs, max_tokens=args.max_tokens, thinking_mode=args.thinking_mode)

        stop_resp = client.post("/stop_profile", headers=admin_headers, json={})
        stop_resp.raise_for_status()

        filler = " token" * max(1, img_row["prompt_tokens"] - 40)
        text_msgs = [
            {"role": "system", "content": f"{ACTION_SYSTEM_PROMPT} ColdText={time.time_ns()}"},
            {"role": "user", "content": filler},
        ]
        text_row = stream_turn(client, args.model, text_msgs, max_tokens=args.max_tokens, thinking_mode=args.thinking_mode)

    time.sleep(1.0)
    top_kernels = summarize_torch_trace(out_dir)
    return {
        "mode": "sglang_trace",
        "model": args.model,
        "resolution": f"{w}x{h}",
        "cold_img_ttft_ms": img_row["ttft_ms"],
        "cold_img_decode_ms": img_row["decode_ms"],
        "cold_img_prompt_tokens": img_row["prompt_tokens"],
        "cold_text_ttft_ms": text_row["ttft_ms"],
        "cold_text_prompt_tokens": text_row["prompt_tokens"],
        "implied_vit_plus_mm_ms": round(img_row["ttft_ms"] - text_row["ttft_ms"], 2),
        "trace_dir": str(out_dir),
        "top_gpu_kernels": top_kernels,
    }


def run_preprocess_bench(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoProcessor

    resize = parse_resize(args.resize)
    frames = load_rgb_frames(args.frames_dir, max(args.counts), resize=resize)
    h, w = frames[0].shape[:2]
    jpeg_blobs: list[bytes] = []
    for rgb in frames:
        buf = BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
        jpeg_blobs.append(buf.getvalue())

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    rows: list[dict[str, Any]] = []
    for count in args.counts:
        blobs = jpeg_blobs[:count]
        messages = [
            {
                "role": "user",
                "content": [*({"type": "image"} for _ in range(count)), {"type": "text", "text": "Act."}],
            }
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        dec_times: list[float] = []
        proc_times: list[float] = []
        tok_count = 0
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            imgs = [Image.open(BytesIO(b)).convert("RGB") for b in blobs]
            dec_times.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            out = processor(text=[prompt], images=imgs, return_tensors="pt")
            proc_times.append((time.perf_counter() - t1) * 1000.0)
            tok_count = int(out["input_ids"].shape[-1])

        rows.append(
            {
                "num_images": count,
                "prompt_tokens": tok_count,
                "cpu_jpeg_decode_p50_ms": round(statistics.median(dec_times), 2),
                "hf_processor_p50_ms": round(statistics.median(proc_times), 2),
                "total_cpu_mm_p50_ms": round(statistics.median(dec_times) + statistics.median(proc_times), 2),
            }
        )

    return {"mode": "preprocess", "model": args.model, "resolution": f"{w}x{h}", "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("server")
    srv.add_argument("--base-url", required=True)
    srv.add_argument("--model", required=True)
    srv.add_argument("--frames-dir", type=Path, required=True)
    srv.add_argument("--steps", type=int, default=28)
    srv.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128])
    srv.add_argument("--stop-ttft-ms", type=float, default=5000.0)
    srv.add_argument("--max-run-s", type=float, default=180.0)
    srv.add_argument("--max-tokens", type=int, default=32)
    srv.add_argument("--thinking-mode", choices=["auto", "on", "off"], default="auto")
    srv.add_argument("--keep-images", type=int, default=0)
    srv.add_argument("--pause-ms", type=int, default=0)
    srv.add_argument("--resize", type=str, default=None)
    srv.add_argument("--out", type=Path, default=None)

    trc = sub.add_parser("trace")
    trc.add_argument("--base-url", required=True)
    trc.add_argument("--model", required=True)
    trc.add_argument("--frames-dir", type=Path, required=True)
    trc.add_argument("--trace-dir", type=Path, default=Path("/tmp/sglang_profiles"))
    trc.add_argument("--admin-key", type=str, default="")
    trc.add_argument("--max-tokens", type=int, default=32)
    trc.add_argument("--thinking-mode", choices=["auto", "on", "off"], default="auto")
    trc.add_argument("--resize", type=str, default=None)
    trc.add_argument("--out", type=Path, default=None)

    pre = sub.add_parser("preprocess")
    pre.add_argument("--model", required=True)
    pre.add_argument("--frames-dir", type=Path, required=True)
    pre.add_argument("--counts", type=int, nargs="+", default=[1, 10, 28])
    pre.add_argument("--repeats", type=int, default=3)
    pre.add_argument("--resize", type=str, default=None)
    pre.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "server":
        report = run_server_profile(args)
    elif args.cmd == "trace":
        report = run_sglang_trace(args)
    else:
        report = run_preprocess_bench(args)

    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
