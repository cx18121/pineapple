from __future__ import annotations

import argparse
import asyncio
import base64
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np
from PIL import Image
import websockets

from backend import SessionConfig, VLLMBackend
from protocol import (
    MSG_ACTION,
    MSG_OPEN,
    MSG_READY,
    compute_dirty_tiles,
    pack_frame,
    pack_json_msg,
    unpack_msg,
)


TARGETS_DIR = Path(__file__).resolve().parent / "targets"
TRACKED_RESOURCE_TYPES = {"Document", "XHR", "Fetch"}


def find_chromium_binary() -> str:
    patterns = [
        str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac*/chrome-headless-shell"),
        str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell"),
        str(Path.home() / "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    for name in ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"]:
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("No Chromium binary found on host")


def start_target_http_server(search_delay_s: float = 0.6, save_delay_s: float = 0.2) -> tuple[ThreadingHTTPServer, str]:
    orders = [
        {"id": "ORD-204", "customer": "Phoenix Cloud", "amount": "$18,500", "status": "Pending"},
        {"id": "ORD-205", "customer": "Phoenix Labs", "amount": "$6,100", "status": "Pending"},
        {"id": "ORD-101", "customer": "Northwind Logistics", "amount": "$4,200", "status": "Pending"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/search":
                time.sleep(search_delay_s)
                q = (parse_qs(parsed.query).get("q", [""])[0]).lower()
                matched = [o for o in orders if q in o["customer"].lower() or q in o["id"].lower()]
                body = json.dumps({"items": matched}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            file_name = parsed.path.lstrip("/") or "moving_target.html"
            file_path = TARGETS_DIR / file_name
            if not file_path.exists():
                self.send_response(404)
                self.end_headers()
                return
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path == "/api/save":
                time.sleep(save_delay_s)
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                for o in orders:
                    if o["id"] == req.get("id"):
                        o["status"] = str(req.get("status", o["status"]))
                body = json.dumps({"id": req.get("id"), "status": req.get("status"), "items": orders[:2]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


class CDPBrowser:
    def __init__(self, width: int = 1280, height: int = 720, chrome_path: str | None = None) -> None:
        self.width = width
        self.height = height
        self.chrome_path = chrome_path or find_chromium_binary()
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmpdir: str | None = None
        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._next_id = 0
        self._pending_cmds: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._pending_net: dict[str, float] = {}
        self._main_frame_id: str | None = None
        self._origin_host: str = ""
        self._loading_frame = False
        self._settled_event = asyncio.Event()
        self._settled_event.set()

    async def start(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self._tmpdir = tempfile.mkdtemp(prefix="pineapple_cdp_")
        cmd = [
            self.chrome_path,
            "--no-first-run",
            "--no-default-browser-check",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-data-dir={self._tmpdir}",
            f"--remote-debugging-port={port}",
            "--remote-allow-origins=*",
            f"--window-size={self.width},{self.height}",
            "about:blank",
        ]
        if "headless-shell" not in self.chrome_path:
            cmd.insert(1, "--headless=new")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url: str | None = None
        for _ in range(80):
            try:
                pages = httpx.get(f"http://127.0.0.1:{port}/json/list", timeout=1.0).json()
                page = next((p for p in pages if p.get("type") == "page"), None)
                if page:
                    ws_url = str(page["webSocketDebuggerUrl"])
                    break
            except Exception:
                await asyncio.sleep(0.05)
        if not ws_url:
            raise RuntimeError("Chromium CDP failed to expose a page target")

        self._ws = await websockets.connect(ws_url, max_size=32 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        await self.send("Page.enable")
        await self.send("Network.enable")
        await self.send("Page.setLifecycleEventsEnabled", {"enabled": True})
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": self.width, "height": self.height, "deviceScaleFactor": 1, "mobile": False},
        )

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        if self._ws is not None:
            await self._ws.close()
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    async def _read_loop(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            msg = json.loads(raw)
            if "id" in msg:
                fut = self._pending_cmds.pop(int(msg["id"]), None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(str(msg["error"])))
                    else:
                        fut.set_result(msg.get("result") or {})
                continue
            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "Page.frameStartedLoading":
                fid = str(params.get("frameId", ""))
                if self._main_frame_id is None or fid == self._main_frame_id:
                    self._loading_frame = True
                    self._settled_event.clear()
            elif method == "Page.loadEventFired":
                self._loading_frame = False
                if not self._pending_net:
                    self._settled_event.set()
            elif method == "Network.requestWillBeSent":
                if params.get("type") in TRACKED_RESOURCE_TYPES:
                    req_url = str((params.get("request") or {}).get("url", ""))
                    if not self._origin_host or urlparse(req_url).netloc == self._origin_host:
                        self._pending_net[str(params["requestId"])] = time.perf_counter()
                        self._settled_event.clear()
            elif method in ("Network.loadingFinished", "Network.loadingFailed"):
                req_id = str(params.get("requestId", ""))
                self._pending_net.pop(req_id, None)
                if not self._pending_net and not self._loading_frame:
                    self._settled_event.set()

    async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._ws is not None
        self._next_id += 1
        cid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_cmds[cid] = fut
        await self._ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, timeout=15.0)

    async def navigate(self, url: str) -> None:
        self._origin_host = urlparse(url).netloc
        self._pending_net.clear()
        self._loading_frame = True
        self._settled_event.clear()
        res = await self.send("Page.navigate", {"url": url})
        if res.get("frameId"):
            self._main_frame_id = str(res["frameId"])
        await self.wait_cdp_settled(timeout_s=5.0)

    async def wait_cdp_settled(self, timeout_s: float = 1.5) -> bool:
        waited = False
        if not self._settled_event.is_set():
            waited = True
            try:
                await asyncio.wait_for(self._settled_event.wait(), timeout=timeout_s)
            except asyncio.TimeoutError:
                cutoff = time.perf_counter() - timeout_s
                for rid in [k for k, ts in self._pending_net.items() if ts <= cutoff]:
                    self._pending_net.pop(rid, None)
                self._loading_frame = False
                if not self._pending_net:
                    self._settled_event.set()
        if waited:
            await self.send(
                "Runtime.evaluate",
                {
                    "expression": "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))",
                    "awaitPromise": True,
                },
            )
        return waited

    async def capture_rgb(self) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        raw = base64.b64decode(res["data"])
        rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
        return rgb, (time.perf_counter() - t0) * 1000.0

    async def evaluate_json(self, expr: str) -> Any:
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return (res.get("result") or {}).get("value")

    async def execute_action(self, act: dict[str, Any]) -> float:
        t0 = time.perf_counter()
        kind = str(act.get("action", "wait"))
        x = int(act.get("x", 0))
        y = int(act.get("y", 0))
        if kind in ("left_click", "double_click", "right_click"):
            clicks = 2 if kind == "double_click" else 1
            button = "right" if kind == "right_click" else "left"
            tasks = [self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})]
            for count in range(1, clicks + 1):
                tasks.append(
                    self.send(
                        "Input.dispatchMouseEvent",
                        {"type": "mousePressed", "x": x, "y": y, "button": button, "clickCount": count},
                    )
                )
                tasks.append(
                    self.send(
                        "Input.dispatchMouseEvent",
                        {"type": "mouseReleased", "x": x, "y": y, "button": button, "clickCount": count},
                    )
                )
            await asyncio.gather(*tasks)
        elif kind == "type_at":
            await asyncio.gather(
                self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}),
                self.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
                self.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
            )
            text = str(act.get("text", ""))
            if text:
                await self.send("Input.insertText", {"text": text})
        elif kind == "type":
            text = str(act.get("text", ""))
            if text:
                await self.send("Input.insertText", {"text": text})
        elif kind == "key":
            key_name = str(act.get("key", ""))
            if key_name:
                key_map = {"Return": "Enter", "Enter": "Enter", "Escape": "Escape", "Tab": "Tab", "BackSpace": "Backspace"}
                mapped = key_map.get(key_name, key_name)
                await self.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": mapped})
                await self.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": mapped})
        elif kind == "scroll":
            dy = int(act.get("scroll_dy", 0))
            await self.send("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x or 640, "y": y or 360, "deltaX": 0, "deltaY": dy})
        elif kind == "wait":
            await asyncio.sleep(0.15)
        return (time.perf_counter() - t0) * 1000.0


async def run_stream_benchmark(args: argparse.Namespace, target_url: str, instruction: str) -> dict[str, Any]:
    browser = CDPBrowser(width=args.width, height=args.height)
    await browser.start()
    try:
        await browser.navigate(target_url)
        async with websockets.connect(args.server_url, max_size=32 * 1024 * 1024) as ws:
            await ws.send(
                pack_json_msg(
                    MSG_OPEN,
                    {
                        "width": args.width,
                        "height": args.height,
                        "tile_size": args.tile_size,
                        "instruction": instruction,
                        "thinking": args.thinking,
                        "stateless_single_frame": args.stateless or args.task == "moving_target",
                        "action_format": args.action_format,
                        "fold_threshold": 16,
                        "fold_chunk": 10,
                    },
                )
            )
            msg_type, ready = unpack_msg(bytes(await ws.recv()))
            assert msg_type == MSG_READY, f"Expected READY, got {msg_type}"

            prev_rgb: np.ndarray | None = None
            bytes_sent = 0
            tile_delta_packets = 0
            full_frame_packets = 0
            spinner_turns = 0
            s1_steps = 0
            s2_steps = 0
            cap_ms_list: list[float] = []
            diff_pack_ms_list: list[float] = []
            wire_server_ms_list: list[float] = []
            ttft_ms_list: list[float] = []
            decode_ms_list: list[float] = []
            exec_ms_list: list[float] = []
            e2e_step_ms_list: list[float] = []
            dirty_ratios: list[float] = []
            t_run_start = time.perf_counter()

            for step_idx in range(args.max_steps):
                s0 = time.perf_counter()
                if args.task == "workflow":
                    await browser.wait_cdp_settled(timeout_s=1.5)
                    wf_now = await browser.evaluate_json("window.__WORKFLOW_STATE__")
                    if wf_now and wf_now.get("spinner_visible"):
                        spinner_turns += 1
                    if wf_now and wf_now.get("done"):
                        break
                elif args.task == "moving_target":
                    mt_now = await browser.evaluate_json("window.__PINEAPPLE_METRICS__")
                    if mt_now and mt_now.get("done"):
                        break
                elif args.task == "url":
                    await browser.wait_cdp_settled(timeout_s=1.0)

                rgb, cap_ms = await browser.capture_rgb()
                cap_ms_list.append(cap_ms)

                d0 = time.perf_counter()
                coords, tiles, dirty_ratio = compute_dirty_tiles(prev_rgb, rgb, tile_size=args.tile_size)
                dirty_ratios.append(dirty_ratio)
                pkt, pkt_kind = pack_frame(
                    step_idx,
                    prev_rgb is None,
                    rgb,
                    coords,
                    tiles,
                    dirty_ratio,
                    tile_size=args.tile_size,
                )
                if pkt_kind == "full_jpeg":
                    full_frame_packets += 1
                else:
                    tile_delta_packets += 1
                diff_pack_ms_list.append((time.perf_counter() - d0) * 1000.0)
                bytes_sent += len(pkt)
                prev_rgb = rgb

                r0 = time.perf_counter()
                await ws.send(pkt)
                resp_type, act = unpack_msg(bytes(await ws.recv()))
                assert resp_type == MSG_ACTION
                wire_server_ms_list.append((time.perf_counter() - r0) * 1000.0)
                ttft_ms_list.append(float(act.get("ttft_ms", 0.0)))
                decode_ms_list.append(float(act.get("decode_ms", 0.0)))
                if act.get("thinking_used"):
                    s2_steps += 1
                else:
                    s1_steps += 1

                if act.get("done"):
                    e2e_step_ms_list.append((time.perf_counter() - s0) * 1000.0)
                    break

                exec_ms = await browser.execute_action(act)
                exec_ms_list.append(exec_ms)
                await asyncio.sleep(0.005)
                e2e_step_ms_list.append((time.perf_counter() - s0) * 1000.0)

            idle_bytes_sent = 0
            if args.idle_check_s > 0:
                await asyncio.sleep(0.1)
                idle_ref, _ = await browser.capture_rgb()
                idle_end = time.perf_counter() + args.idle_check_s
                while time.perf_counter() < idle_end:
                    idle_rgb, _ = await browser.capture_rgb()
                    idle_coords, _, _ = compute_dirty_tiles(idle_ref, idle_rgb, tile_size=args.tile_size)
                    if idle_coords:
                        idle_bytes_sent += len(idle_coords)
                    idle_ref = idle_rgb
                    await asyncio.sleep(0.1)

            wall_s = time.perf_counter() - t_run_start
            if args.screenshot_out:
                final_rgb, _ = await browser.capture_rgb()
                args.screenshot_out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(final_rgb).save(args.screenshot_out, quality=90)
            dom_metrics = await browser.evaluate_json(
                "window.__PINEAPPLE_METRICS__ || window.__WORKFLOW_STATE__ || {page_text: (document.body && document.body.innerText || '').slice(0, 600)}"
            )
            return {
                "mode": "pineapple_stream",
                "task": args.task,
                "url": target_url,
                "session_id": ready["session_id"],
                "steps": len(e2e_step_ms_list),
                "s1_steps": s1_steps,
                "s2_steps": s2_steps,
                "wall_s": round(wall_s, 3),
                "bytes_sent_kb": round(bytes_sent / 1024.0, 1),
                "tile_delta_packets": tile_delta_packets,
                "full_frame_packets": full_frame_packets,
                "spinner_turns": spinner_turns,
                "idle_bytes_sent": idle_bytes_sent,
                "dirty_ratio_p50": round(statistics.median(dirty_ratios), 4) if dirty_ratios else 0.0,
                "capture_p50_ms": round(statistics.median(cap_ms_list), 2) if cap_ms_list else 0.0,
                "diff_pack_p50_ms": round(statistics.median(diff_pack_ms_list), 2) if diff_pack_ms_list else 0.0,
                "wire_plus_server_p50_ms": round(statistics.median(wire_server_ms_list), 2) if wire_server_ms_list else 0.0,
                "ttft_p50_ms": round(statistics.median(ttft_ms_list), 2) if ttft_ms_list else 0.0,
                "decode_p50_ms": round(statistics.median(decode_ms_list), 2) if decode_ms_list else 0.0,
                "exec_p50_ms": round(statistics.median(exec_ms_list), 2) if exec_ms_list else 0.0,
                "e2e_step_p50_ms": round(statistics.median(e2e_step_ms_list), 2) if e2e_step_ms_list else 0.0,
                "dom_metrics": dom_metrics,
            }
    finally:
        await browser.close()


async def run_turnbased_baseline(args: argparse.Namespace, target_url: str, instruction: str) -> dict[str, Any]:
    browser = CDPBrowser(width=args.width, height=args.height)
    await browser.start()
    backend = VLLMBackend(base_url=args.vllm_url, model=args.model)
    sid = "turnbased_0"
    backend.open_session(
        sid,
        SessionConfig(
            width=args.width,
            height=args.height,
            instruction=instruction,
            thinking=args.thinking,
            stateless_single_frame=args.stateless or args.task == "moving_target",
            action_format=args.action_format,
        ),
    )
    try:
        await browser.navigate(target_url)
        spinner_turns = 0
        e2e_step_ms_list: list[float] = []
        ttft_ms_list: list[float] = []
        decode_ms_list: list[float] = []
        t_start = time.perf_counter()

        for step_idx in range(args.max_steps):
            s0 = time.perf_counter()
            if args.task == "workflow":
                wf_now = await browser.evaluate_json("window.__WORKFLOW_STATE__")
                if wf_now and wf_now.get("spinner_visible"):
                    spinner_turns += 1
                if wf_now and wf_now.get("done"):
                    break
            elif args.task == "moving_target":
                mt_now = await browser.evaluate_json("window.__PINEAPPLE_METRICS__")
                if mt_now and mt_now.get("done"):
                    break

            rgb, _ = await browser.capture_rgb()
            res = await asyncio.to_thread(backend.step, sid, rgb, step_idx, False)
            ttft_ms_list.append(res.ttft_ms)
            decode_ms_list.append(res.decode_ms)
            if res.done:
                e2e_step_ms_list.append((time.perf_counter() - s0) * 1000.0)
                break
            await browser.execute_action(res.to_dict())
            await asyncio.sleep(args.turnbased_pause_ms / 1000.0)
            e2e_step_ms_list.append((time.perf_counter() - s0) * 1000.0)

        wall_s = time.perf_counter() - t_start
        dom_metrics = await browser.evaluate_json(
            "window.__PINEAPPLE_METRICS__ || window.__WORKFLOW_STATE__ || {}"
        )
        return {
            "mode": "turnbased_vllm",
            "task": args.task,
            "steps": len(e2e_step_ms_list),
            "wall_s": round(wall_s, 3),
            "spinner_turns": spinner_turns,
            "ttft_p50_ms": round(statistics.median(ttft_ms_list), 2) if ttft_ms_list else 0.0,
            "decode_p50_ms": round(statistics.median(decode_ms_list), 2) if decode_ms_list else 0.0,
            "e2e_step_p50_ms": round(statistics.median(e2e_step_ms_list), 2) if e2e_step_ms_list else 0.0,
            "dom_metrics": dom_metrics,
        }
    finally:
        backend.close_session(sid)
        backend.close()
        await browser.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stream", "turnbased"], default="stream")
    parser.add_argument("--task", choices=["moving_target", "workflow", "url"], default="moving_target")
    parser.add_argument("--url", default="")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--server-url", default="ws://127.0.0.1:8765")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--action-format", choices=["tool", "compact"], default="compact")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--stateless", action="store_true")
    parser.add_argument("--idle-check-s", type=float, default=0.0)
    parser.add_argument("--turnbased-pause-ms", type=int, default=250)
    parser.add_argument("--screenshot-out", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    http_srv = None
    try:
        if args.task == "url":
            if not args.url or not args.instruction:
                parser.error("--task url requires --url and --instruction")
            url = args.url
            instruction = args.instruction
        else:
            http_srv, base_http = start_target_http_server()
            if args.task == "moving_target":
                url = f"{base_http}/moving_target.html?rounds={args.rounds}"
                instruction = "Click the red TARGET button immediately. If the green COMPLETE banner is shown, call terminate with status success."
            else:
                url = f"{base_http}/workflow_app.html"
                instruction = (
                    "Search for 'Phoenix', click Edit on order ORD-204 (Phoenix Cloud), "
                    "select Approved, click Save Changes, and once the green SAVED banner appears call terminate with status success."
                )

        if args.mode == "stream":
            result = asyncio.run(run_stream_benchmark(args, url, instruction))
        else:
            result = asyncio.run(run_turnbased_baseline(args, url, instruction))
    finally:
        if http_srv is not None:
            http_srv.shutdown()

    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
