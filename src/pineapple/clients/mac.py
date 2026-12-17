from __future__ import annotations

import argparse
import asyncio
import base64
from datetime import datetime
import json
from pathlib import Path
import statistics
import struct
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import websockets

from pineapple.protocol import (
    MSG_ACTION,
    MSG_ENV_STATE,
    MSG_INTERRUPT,
    MSG_OPEN,
    MSG_READY,
    compute_dirty_tiles,
    pack_frame,
    pack_json_msg,
    unpack_msg,
)


HELPER_SRC = Path(__file__).resolve().parent / "mac_helper.swift"
HELPER_BIN = Path(__file__).resolve().parents[3] / ".mac_helper"
RUNS_DIR = Path(__file__).resolve().parents[3] / "runs"
FRAME_HDR = struct.Struct("!IIII")


def ensure_mac_helper() -> Path:
    if HELPER_BIN.exists() and HELPER_BIN.stat().st_mtime >= HELPER_SRC.stat().st_mtime:
        return HELPER_BIN
    subprocess.run(
        [
            "swiftc",
            "-O",
            str(HELPER_SRC),
            "-o",
            str(HELPER_BIN),
            "-framework",
            "ScreenCaptureKit",
            "-framework",
            "CoreGraphics",
            "-framework",
            "CoreMedia",
            "-framework",
            "CoreVideo",
            "-framework",
            "ApplicationServices",
            "-framework",
            "AppKit",
        ],
        check=True,
    )
    return HELPER_BIN


def save_annotated_frame(
    rgb: np.ndarray,
    frames_dir: Path,
    step_idx: int,
    act: dict[str, Any],
    cap_x: int,
    cap_y: int,
) -> tuple[str, str]:
    raw_name = f"step_{step_idx:03d}.jpg"
    ann_name = f"step_{step_idx:03d}_click.jpg"
    img = Image.fromarray(rgb)
    img.save(frames_dir / raw_name, format="JPEG", quality=85)

    ann = img.copy()
    draw = ImageDraw.Draw(ann)
    kind = str(act.get("action", "wait"))
    if kind in ("left_click", "double_click", "right_click", "hover", "type_at", "scroll", "drag"):
        r = 16
        draw.ellipse((cap_x - r, cap_y - r, cap_x + r, cap_y + r), outline=(255, 0, 128), width=4)
        draw.line((cap_x - 24, cap_y, cap_x + 24, cap_y), fill=(0, 255, 255), width=2)
        draw.line((cap_x, cap_y - 24, cap_x, cap_y + 24), fill=(0, 255, 255), width=2)
        if kind == "drag":
            ex = int(act.get("end_x", cap_x))
            ey = int(act.get("end_y", cap_y))
            draw.line((cap_x, cap_y, ex, ey), fill=(255, 200, 0), width=4)
            draw.ellipse((ex - 10, ey - 10, ex + 10, ey + 10), outline=(0, 255, 128), width=4)
    label = f"s{step_idx} {'S2' if act.get('thinking_used') else 'S1'} {kind} ({act.get('norm_x')},{act.get('norm_y')}) {act.get('text') or act.get('key') or ''}"
    draw.rectangle((8, 8, min(rgb.shape[1] - 8, 8 + len(label) * 7 + 16), 34), fill=(15, 23, 42))
    draw.text((16, 14), label[:140], fill=(255, 255, 255))
    ann.save(frames_dir / ann_name, format="JPEG", quality=85)
    return raw_name, ann_name


class MacDesktop:
    def __init__(self, cap_width: int = 1280, cap_height: int = 832) -> None:
        self.cap_width = cap_width
        self.cap_height = cap_height
        self._proc: subprocess.Popen[bytes] | None = None
        self.logical_w = 0
        self.logical_h = 0

    def start(self) -> dict[str, Any]:
        binary = ensure_mac_helper()
        self._proc = subprocess.Popen(
            [str(binary), str(self.cap_width), str(self.cap_height)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        info = self.info()
        self.logical_w = int(info["logical_w"])
        self.logical_h = int(info["logical_h"])
        if info["cap_w"] > 0 and info["cap_h"] > 0:
            self.cap_width = int(info["cap_w"])
            self.cap_height = int(info["cap_h"])
        return info

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._write_cmd("QUIT")
        except Exception:
            pass
        self._proc.terminate()
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def _write_cmd(self, cmd: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((cmd + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _read_exact(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            part = self._proc.stdout.read(remaining)
            if not part:
                raise EOFError("mac_helper closed stdout unexpectedly")
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def _read_line(self) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise EOFError("mac_helper closed stdout unexpectedly")
        return line.decode("utf-8").strip()

    def info(self) -> dict[str, Any]:
        self._write_cmd("INFO")
        return json.loads(self._read_line())

    def env_state(self) -> str:
        self._write_cmd("ENV_STATE")
        return str(json.loads(self._read_line()).get("state", ""))

    def abort_status(self) -> dict[str, Any]:
        self._write_cmd("ABORT_STATUS")
        return json.loads(self._read_line())

    def mouse_pos(self) -> tuple[int, int]:
        self._write_cmd("MOUSE_POS")
        d = json.loads(self._read_line())
        return int(d["x"]), int(d["y"])

    def capture_rgb(self) -> tuple[np.ndarray, int, float]:
        t0 = time.perf_counter()
        self._write_cmd("FRAME")
        hdr = self._read_exact(FRAME_HDR.size)
        w, h, seq, byte_len = FRAME_HDR.unpack(hdr)
        raw = self._read_exact(byte_len)
        if w <= 0 or h <= 0 or byte_len <= 0:
            raise RuntimeError("macOS ScreenCaptureKit returned an empty frame (display asleep or locked)")
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return rgb, seq, (time.perf_counter() - t0) * 1000.0

    def map_to_logical(self, cap_x: int, cap_y: int) -> tuple[int, int]:
        lx = int(round((cap_x / max(1, self.cap_width)) * self.logical_w))
        ly = int(round((cap_y / max(1, self.cap_height)) * self.logical_h))
        return max(0, min(self.logical_w - 1, lx)), max(0, min(self.logical_h - 1, ly))

    def execute_action(self, act: dict[str, Any]) -> tuple[tuple[int, int] | None, float]:
        t0 = time.perf_counter()
        kind = str(act.get("action", "wait"))
        lx, ly = self.map_to_logical(int(act.get("x", 0)), int(act.get("y", 0)))
        moved_to: tuple[int, int] | None = None

        if kind == "left_click":
            self._write_cmd(f"CLICK {lx} {ly}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "double_click":
            self._write_cmd(f"DOUBLE_CLICK {lx} {ly}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "triple_click":
            self._write_cmd(f"DOUBLE_CLICK {lx} {ly}")
            self._read_line()
            self._write_cmd(f"CLICK {lx} {ly}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "right_click":
            self._write_cmd(f"RIGHT_CLICK {lx} {ly}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "hover":
            self._write_cmd(f"HOVER {lx} {ly}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "drag":
            ex, ey = self.map_to_logical(int(act.get("end_x", 0)), int(act.get("end_y", 0)))
            self._write_cmd(f"DRAG {lx} {ly} {ex} {ey}")
            self._read_line()
            moved_to = (ex, ey)
        elif kind == "type_at":
            b64 = base64.b64encode(str(act.get("text", "")).encode("utf-8")).decode("ascii")
            cmd = "TYPE_REPLACE" if act.get("replace") else "TYPE"
            self._write_cmd(f"{cmd} {lx} {ly} {b64}")
            self._read_line()
            if act.get("submit"):
                time.sleep(0.06)
                self._write_cmd("KEY enter")
                self._read_line()
            moved_to = (lx, ly)
        elif kind == "type":
            b64 = base64.b64encode(str(act.get("text", "")).encode("utf-8")).decode("ascii")
            cmd = "TYPE_RAW_REPLACE" if act.get("replace") else "TYPE_RAW"
            self._write_cmd(f"{cmd} {b64}")
            self._read_line()
            if act.get("submit"):
                time.sleep(0.06)
                self._write_cmd("KEY enter")
                self._read_line()
        elif kind == "open_app":
            app_name = str(act.get("app") or act.get("text") or "").strip()
            if app_name:
                b64 = base64.b64encode(app_name.encode("utf-8")).decode("ascii")
                self._write_cmd(f"OPEN_APP {b64}")
                self._read_line()
        elif kind == "key":
            key = str(act.get("key", "")).strip()
            if key:
                self._write_cmd(f"KEY {key}")
                self._read_line()
        elif kind == "scroll":
            dy = int(act.get("scroll_dy", 0))
            self._write_cmd(f"SCROLL {lx} {ly} {dy}")
            self._read_line()
            moved_to = (lx, ly)
        elif kind == "wait":
            wait_s = float(act.get("wait_s") or 0.2)
            time.sleep(min(max(wait_s, 0.1), 5.0))
        prev_kind = kind
        for sub in act.get("extra_actions") or []:
            time.sleep(0.22 if prev_kind in ("open_app", "key") else 0.08)
            sub_moved, _ = self.execute_action({**sub, "extra_actions": []})
            if sub_moved is not None:
                moved_to = sub_moved
            prev_kind = str(sub.get("action", ""))
        return moved_to, (time.perf_counter() - t0) * 1000.0


async def run_mac_session(args: argparse.Namespace) -> dict[str, Any]:
    desktop = MacDesktop(cap_width=args.width, cap_height=args.height)
    info = desktop.start()
    if not info.get("screen_ok"):
        desktop.close()
        raise RuntimeError(
            "Screen Recording permission is not granted for this terminal. "
            "Enable it in System Settings -> Privacy & Security -> Screen Recording."
        )
    if not args.dry_run and not info.get("ax_ok"):
        desktop.close()
        raise RuntimeError(
            "Accessibility permission is not granted for this terminal. "
            "Enable it in System Settings -> Privacy & Security -> Accessibility (or pass --dry-run)."
        )

    try:
        async with websockets.connect(args.server_url, max_size=32 * 1024 * 1024) as ws:
            await ws.send(
                pack_json_msg(
                    MSG_OPEN,
                    {
                        "width": desktop.cap_width,
                        "height": desktop.cap_height,
                        "tile_size": args.tile_size,
                        "instruction": args.task,
                        "thinking": args.thinking,
                        "stateless_single_frame": args.stateless,
                        "action_format": args.action_format,
                        "os_hint": "macos",
                        "rollover_token_limit": 48_000,
                    },
                )
            )
            msg_type, ready = unpack_msg(bytes(await ws.recv()))
            assert msg_type == MSG_READY
            session_id = str(ready["session_id"])

            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = RUNS_DIR / f"{ts_tag}_{session_id}"
            frames_dir = run_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            trace_path = run_dir / "trace.jsonl"
            print(f"session={session_id} trace_dir={run_dir} display={desktop.logical_w}x{desktop.logical_h}", flush=True)

            prev_rgb: np.ndarray | None = None
            pre_action_rgb: np.ndarray | None = None
            bytes_sent = 0
            s1_steps = 0
            s2_steps = 0
            preemptions = 0
            next_frame_id = 0
            final_result = ""
            cap_ms_list: list[float] = []
            wire_ms_list: list[float] = []
            ttft_ms_list: list[float] = []
            decode_ms_list: list[float] = []
            aborted_by_user = False

            async def capture_settled_frame(
                action_ref: np.ndarray | None,
                wire_ref: np.ndarray | None,
            ) -> tuple[np.ndarray, int, float, list[tuple[int, int]], np.ndarray, float]:
                rgb, seq, cap_ms = desktop.capture_rgb()
                if action_ref is None or args.dry_run:
                    coords, tiles, dirty_ratio = compute_dirty_tiles(wire_ref, rgb, tile_size=args.tile_size)
                    return rgb, seq, cap_ms, coords, tiles, dirty_ratio

                wait_deadline = time.perf_counter() + (args.wait_change_ms / 1000.0)
                _, _, changed_ratio = compute_dirty_tiles(action_ref, rgb, tile_size=args.tile_size)
                while changed_ratio == 0.0 and time.perf_counter() < wait_deadline:
                    await asyncio.sleep(0.015)
                    rgb, seq, cap_ms = desktop.capture_rgb()
                    _, _, changed_ratio = compute_dirty_tiles(action_ref, rgb, tile_size=args.tile_size)

                if changed_ratio > 0.0 and args.settle_ms > 0:
                    settle_deadline = time.perf_counter() + (args.settle_ms / 1000.0)
                    last_rgb = rgb
                    while time.perf_counter() < settle_deadline:
                        await asyncio.sleep(0.025)
                        next_rgb, next_seq, next_cap_ms = desktop.capture_rgb()
                        _, _, step_delta = compute_dirty_tiles(last_rgb, next_rgb, tile_size=args.tile_size)
                        last_rgb = next_rgb
                        rgb, seq, cap_ms = next_rgb, next_seq, next_cap_ms
                        if step_delta < 0.005:
                            break

                coords, tiles, dirty_ratio = compute_dirty_tiles(wire_ref, rgb, tile_size=args.tile_size)
                return rgb, seq, cap_ms, coords, tiles, dirty_ratio

            with trace_path.open("w", encoding="utf-8") as trace_f:
                for step_idx in range(args.max_steps):
                    if not args.dry_run and desktop.abort_status().get("aborted"):
                        await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                        aborted_by_user = True
                        print(f"[step {step_idx}] ABORT HOTKEY (Cmd+Shift+.) -> stopping.", flush=True)
                        break

                    rgb, seq, cap_ms, coords, tiles, dirty_ratio = await capture_settled_frame(pre_action_rgb, prev_rgb)
                    cap_ms_list.append(cap_ms)
                    env_text = desktop.env_state()
                    if env_text:
                        await ws.send(pack_json_msg(MSG_ENV_STATE, {"state": env_text}))

                    force_thinking = (
                        prev_rgb is not None
                        and args.think_on_transition
                        and dirty_ratio >= 0.45
                    )

                    d0 = time.perf_counter()
                    frame_id = next_frame_id
                    next_frame_id += 1
                    pkt, pkt_kind = pack_frame(
                        frame_id,
                        prev_rgb is None,
                        rgb,
                        coords,
                        tiles,
                        dirty_ratio,
                        tile_size=args.tile_size,
                        force_thinking=force_thinking,
                    )
                    diff_pack_ms = (time.perf_counter() - d0) * 1000.0
                    bytes_sent += len(pkt)
                    prev_rgb = rgb

                    r0 = time.perf_counter()
                    await ws.send(pkt)
                    preempts_this_step = 0
                    act: dict[str, Any] | None = None
                    recv_task: asyncio.Task[Any] = asyncio.create_task(ws.recv())
                    try:
                        while True:
                            done_set, _ = await asyncio.wait({recv_task}, timeout=0.06)
                            if recv_task in done_set:
                                resp_type, cand = unpack_msg(bytes(recv_task.result()))
                                assert resp_type == MSG_ACTION
                                if int(cand.get("frame_id", frame_id)) == frame_id:
                                    act = cand
                                    break
                                recv_task = asyncio.create_task(ws.recv())
                                continue
                            if not args.dry_run and desktop.abort_status().get("aborted"):
                                await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                                aborted_by_user = True
                                print("[abort] Cmd+Shift+. pressed mid-turn -> stopping.", flush=True)
                                break
                            if (
                                not args.dry_run
                                and preempts_this_step < 2
                                and (time.perf_counter() - r0) >= 0.25
                            ):
                                live_rgb, live_seq, live_cap_ms = desktop.capture_rgb()
                                _, _, jump = compute_dirty_tiles(rgb, live_rgb, tile_size=args.tile_size)
                                if jump >= 0.25:
                                    await asyncio.sleep(0.04)
                                    live_rgb, live_seq, live_cap_ms = desktop.capture_rgb()
                                    coords, tiles, dirty_ratio = compute_dirty_tiles(
                                        prev_rgb, live_rgb, tile_size=args.tile_size
                                    )
                                    await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                                    env_text = desktop.env_state()
                                    if env_text:
                                        await ws.send(pack_json_msg(MSG_ENV_STATE, {"state": env_text}))
                                    frame_id = next_frame_id
                                    next_frame_id += 1
                                    pkt, pkt_kind = pack_frame(
                                        frame_id,
                                        False,
                                        live_rgb,
                                        coords,
                                        tiles,
                                        dirty_ratio,
                                        tile_size=args.tile_size,
                                        force_thinking=args.think_on_transition and dirty_ratio >= 0.45,
                                    )
                                    bytes_sent += len(pkt)
                                    rgb, seq, cap_ms = live_rgb, live_seq, live_cap_ms
                                    prev_rgb = live_rgb
                                    r0 = time.perf_counter()
                                    await ws.send(pkt)
                                    preempts_this_step += 1
                                    preemptions += 1
                                    if not args.quiet:
                                        print(
                                            f"[{step_idx:2d} PREEMPT] screen jumped dirty={jump:.2f} -> cancelled stale turn, sent frame {frame_id}",
                                            flush=True,
                                        )
                    finally:
                        if not recv_task.done():
                            recv_task.cancel()
                            try:
                                await recv_task
                            except asyncio.CancelledError:
                                pass
                    if aborted_by_user or act is None:
                        break
                    wire_ms = (time.perf_counter() - r0) * 1000.0
                    wire_ms_list.append(wire_ms)
                    ttft_ms_list.append(float(act.get("ttft_ms", 0.0)))
                    decode_ms_list.append(float(act.get("decode_ms", 0.0)))

                    if act.get("thinking_used"):
                        s2_steps += 1
                    else:
                        s1_steps += 1

                    cap_x = int(act.get("x", 0))
                    cap_y = int(act.get("y", 0))
                    lx, ly = desktop.map_to_logical(cap_x, cap_y)
                    raw_file, ann_file = save_annotated_frame(rgb, frames_dir, step_idx, act, cap_x, cap_y)

                    if not args.quiet:
                        sys_tag = "S2" if act.get("thinking_used") else "S1"
                        reas_snip = str(act.get("reasoning") or "").replace("\n", " ")[:90]
                        extra_tag = f" (+{len(act.get('extra_actions') or [])})" if act.get("extra_actions") else ""
                        print(
                            f"[{step_idx:2d} {sys_tag}] cap={cap_ms:4.1f}ms gpu={wire_ms:5.1f}ms "
                            f"({act['ttft_ms']:.0f}+{act['decode_ms']:.0f}) H={act.get('action_entropy',0):.2f} "
                            f"rev={act.get('revisit_count',0)} dirty={dirty_ratio:.2f} "
                            f"-> {act['action']}{extra_tag} ({lx},{ly}) {act.get('app') or act.get('text') or act.get('key') or ''}"
                            + (f" | think: {reas_snip}" if reas_snip else ""),
                            flush=True,
                        )

                    exec_ms = 0.0
                    executed = False
                    if not act.get("done") and not args.dry_run:
                        if desktop.abort_status().get("aborted"):
                            await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                            aborted_by_user = True
                            print("[abort] Cmd+Shift+. pressed mid-turn -> stopping.", flush=True)
                            break
                        await asyncio.sleep(0.02)
                        pre_action_rgb, _, _ = desktop.capture_rgb()
                        _, exec_ms = desktop.execute_action(act)
                        executed = True

                    record = {
                        "step": step_idx,
                        "ts": round(time.time(), 3),
                        "frame_seq": seq,
                        "frame_file": raw_file,
                        "annotated_file": ann_file,
                        "packet_type": pkt_kind,
                        "packet_bytes": len(pkt),
                        "dirty_tiles": len(coords),
                        "dirty_ratio": round(dirty_ratio, 4),
                        "capture_ms": round(cap_ms, 2),
                        "diff_pack_ms": round(diff_pack_ms, 2),
                        "wire_plus_gpu_ms": round(wire_ms, 2),
                        "server_ms": act.get("server_ms"),
                        "ttft_ms": act.get("ttft_ms"),
                        "decode_ms": act.get("decode_ms"),
                        "exec_ms": round(exec_ms, 2),
                        "prompt_tokens": act.get("prompt_tokens"),
                        "completion_tokens": act.get("completion_tokens"),
                        "cached_tokens": act.get("cached_tokens"),
                        "thinking_used": act.get("thinking_used"),
                        "escalation_reason": act.get("escalation_reason"),
                        "revisit_count": act.get("revisit_count"),
                        "action_entropy": act.get("action_entropy"),
                        "min_top1_prob": act.get("min_top1_prob"),
                        "prompt_text": act.get("prompt_text"),
                        "reasoning": act.get("reasoning"),
                        "raw_output": act.get("raw_output"),
                        "raw_error": act.get("raw_error"),
                        "action": act.get("action"),
                        "norm_xy": [act.get("norm_x"), act.get("norm_y")],
                        "logical_xy": [lx, ly],
                        "text": act.get("text"),
                        "key": act.get("key"),
                        "executed": executed,
                    }
                    trace_f.write(json.dumps(record) + "\n")
                    trace_f.flush()

                    if act.get("done"):
                        if act.get("result"):
                            final_result = str(act.get("result"))
                        break
                    if args.dry_run:
                        await asyncio.sleep(0.2)

            summary = {
                "session_id": session_id,
                "run_dir": str(run_dir),
                "task": args.task,
                "action_format": args.action_format,
                "dry_run": args.dry_run,
                "aborted_by_user": aborted_by_user,
                "steps": len(wire_ms_list),
                "s1_steps": s1_steps,
                "s2_steps": s2_steps,
                "preemptions": preemptions,
                "result": final_result,
                "bytes_sent_kb": round(bytes_sent / 1024.0, 1),
                "capture_p50_ms": round(statistics.median(cap_ms_list), 2) if cap_ms_list else 0.0,
                "wire_plus_gpu_p50_ms": round(statistics.median(wire_ms_list), 2) if wire_ms_list else 0.0,
                "ttft_p50_ms": round(statistics.median(ttft_ms_list), 2) if ttft_ms_list else 0.0,
                "decode_p50_ms": round(statistics.median(decode_ms_list), 2) if decode_ms_list else 0.0,
            }
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary
    finally:
        desktop.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-url", default="ws://127.0.0.1:8765")
    parser.add_argument("--task", required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--action-format", choices=["tool", "compact"], default="tool")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--think-on-transition", action="store_true")
    parser.add_argument("--stateless", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--wait-change-ms", type=int, default=350)
    parser.add_argument("--settle-ms", type=int, default=700)
    args = parser.parse_args()

    try:
        report = asyncio.run(run_mac_session(args))
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C.", flush=True)
        return
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
