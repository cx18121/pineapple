from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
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

from pineapple.backend import SessionConfig, VLLMBackend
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


TARGETS_DIR = Path(__file__).resolve().parents[3] / "targets"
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
            if self.path == "/api/submit_ticket":
                time.sleep(0.35)
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                code = str(req.get("code", "")).strip()
                note = str(req.get("note", "")).strip()
                if code == "SUP-401-URGENT" and "café ✓" in note:
                    body = json.dumps({"ok": True, "code": code, "note": note}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = json.dumps(
                        {
                            "ok": False,
                            "error": "Validation error: Ticket code must be SUP-401-URGENT and note must include 'café ✓'.",
                        }
                    ).encode("utf-8")
                    self.send_response(422)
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
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        chrome_path: str | None = None,
        use_screencast: bool = True,
        ring_size: int = 4,
    ) -> None:
        self.width = width
        self.height = height
        self.chrome_path = chrome_path or find_chromium_binary()
        self.use_screencast = use_screencast
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmpdir: str | None = None
        self._cdp_port: int = 0
        self._active_target_id: str = ""
        self._tab_order: list[str] = []
        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._next_id = 0
        self._pending_cmds: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._pending_net: dict[str, float] = {}
        self._main_frame_id: str | None = None
        self._origin_host: str = ""
        self._loading_frame = False
        self._navigating_url: str = ""
        self._settled_event = asyncio.Event()
        self._settled_event.set()
        self._frames: deque[tuple[int, float, bytes]] = deque(maxlen=max(1, ring_size))
        self._frame_seq: int = 0
        self._frame_ts: float = 0.0
        self._min_capture_seq: int = 0
        self._min_capture_ts: float = 0.0
        self._frame_event = asyncio.Event()
        self._decoded_seq: int = -1
        self._decoded_rgb: np.ndarray | None = None

    def _list_page_targets(self) -> list[dict[str, Any]]:
        pages = httpx.get(f"http://127.0.0.1:{self._cdp_port}/json/list", timeout=2.0).json()
        page_list = [p for p in pages if p.get("type") == "page" and p.get("webSocketDebuggerUrl")]
        by_id = {str(p["id"]): p for p in page_list}
        self._tab_order = [tid for tid in self._tab_order if tid in by_id]
        for p in page_list:
            tid = str(p["id"])
            if tid not in self._tab_order:
                self._tab_order.append(tid)
        return [by_id[tid] for tid in self._tab_order]

    async def _attach_target(self, target_id: str, ws_url: str, page_url: str = "") -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        self._pending_cmds.clear()
        self._pending_net.clear()
        self._main_frame_id = None
        self._loading_frame = False
        self._navigating_url = ""
        self._settled_event.set()
        self._frames.clear()
        self._frame_seq = 0
        self._min_capture_seq = 0
        self._frame_event.clear()
        self._decoded_seq = -1
        self._decoded_rgb = None
        if page_url:
            self._origin_host = urlparse(page_url).netloc

        self._active_target_id = target_id
        self._ws = await websockets.connect(ws_url, max_size=32 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        await self.send("Page.enable")
        await self.send("Network.enable")
        await self.send("Page.setLifecycleEventsEnabled", {"enabled": True})
        ft = await self.send("Page.getFrameTree")
        frame_id = str(((ft.get("frameTree") or {}).get("frame") or {}).get("id") or "")
        if frame_id:
            self._main_frame_id = frame_id
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": self.width, "height": self.height, "deviceScaleFactor": 1, "mobile": False},
        )
        if self.use_screencast:
            await self.send(
                "Page.startScreencast",
                {
                    "format": "png",
                    "maxWidth": self.width,
                    "maxHeight": self.height,
                    "everyNthFrame": 1,
                },
            )

    async def start(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self._cdp_port = port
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

        first_page: dict[str, Any] | None = None
        for _ in range(80):
            try:
                pages = self._list_page_targets()
                if pages:
                    first_page = pages[0]
                    break
            except Exception:
                await asyncio.sleep(0.05)
        if not first_page:
            raise RuntimeError("Chromium CDP failed to expose a page target")

        await self._attach_target(str(first_page["id"]), str(first_page["webSocketDebuggerUrl"]))

    async def open_tab(self, url: str) -> None:
        created = await self.send("Target.createTarget", {"url": "about:blank"})
        new_id = str(created["targetId"])
        target_info: dict[str, Any] | None = None
        for _ in range(40):
            pages = self._list_page_targets()
            target_info = next((p for p in pages if str(p["id"]) == new_id), None)
            if target_info is not None:
                break
            await asyncio.sleep(0.05)
        if target_info is None:
            raise RuntimeError(f"Failed to discover new CDP tab {new_id}")
        await self.send("Target.activateTarget", {"targetId": new_id})
        await self._attach_target(new_id, str(target_info["webSocketDebuggerUrl"]), page_url=url)
        await self.navigate(url)

    async def switch_tab(self, delta: int = 0, index_1based: int | None = None) -> bool:
        pages = self._list_page_targets()
        if len(pages) <= 1:
            return False
        ids = [str(p["id"]) for p in pages]
        if index_1based is not None:
            idx = max(0, min(len(pages) - 1, index_1based - 1))
        else:
            cur = ids.index(self._active_target_id) if self._active_target_id in ids else 0
            idx = (cur + delta) % len(pages)
        target = pages[idx]
        tid = str(target["id"])
        if tid == self._active_target_id:
            return False
        await self.send("Target.activateTarget", {"targetId": tid})
        await self._attach_target(tid, str(target["webSocketDebuggerUrl"]), page_url=str(target.get("url", "")))
        await self.wait_cdp_settled(timeout_s=1.0)
        return True

    async def get_env_state(self) -> str:
        pages = self._list_page_targets()
        tab_part = ""
        if len(pages) > 1:
            tab_bits = []
            for idx, p in enumerate(pages, start=1):
                mark = "*" if str(p["id"]) == self._active_target_id else ""
                title = str(p.get("title") or p.get("url") or f"Tab{idx}")[:24]
                tab_bits.append(f"[{idx}]{mark} {title}")
            tab_part = f"Tabs: {' | '.join(tab_bits)} (switch: ctrl+tab)"
        if self._loading_frame:
            active_url = next(
                (str(p.get("url", "")) for p in pages if str(p["id"]) == self._active_target_id),
                "",
            )
            nav_parts = [f"URL: {self._navigating_url or active_url}"]
            if tab_part:
                nav_parts.append(tab_part)
            nav_parts.append("Status: navigating")
            return " | ".join(nav_parts)
        info = await self.evaluate_json(
            "(() => {"
            " const doc = document.documentElement;"
            " const maxS = Math.max(0, (doc.scrollHeight || 0) - window.innerHeight);"
            " const pct = maxS > 0 ? Math.round((window.scrollY / maxS) * 100) : 0;"
            " const ae = document.activeElement;"
            " const tag = ae ? (ae.tagName.toLowerCase() + (ae.id ? '#' + ae.id : '')) : 'none';"
            " let sel = null;"
            " if (ae && ae.tagName === 'SELECT') {"
            "   const opts = Array.from(ae.options).map(o => o.text.trim()).slice(0, 12);"
            "   const cur = ae.options[ae.selectedIndex] ? ae.options[ae.selectedIndex].text.trim() : '';"
            "   sel = {current: cur, options: opts};"
            " }"
            " return {path: location.pathname || location.href, scroll_pct: pct, scrollable: maxS > 20, focus: tag, select: sel};"
            "})()"
        ) or {}
        parts = [f"URL: {info.get('path', '')}"]
        if tab_part:
            parts.append(tab_part)
        if info.get("scrollable"):
            parts.append(f"Scroll: {info.get('scroll_pct', 0)}%")
        focus_str = str(info.get("focus", "body"))
        sel_info = info.get("select")
        if isinstance(sel_info, dict) and sel_info.get("options"):
            opts_str = ", ".join(str(o) for o in sel_info["options"])
            focus_str += f" [current: {sel_info.get('current', '')} | options: {opts_str}]"
        parts.append(f"Focus: {focus_str}")
        return " | ".join(parts)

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
            if method == "Page.frameStartedNavigating":
                fid = str(params.get("frameId", ""))
                if self._main_frame_id is None or fid == self._main_frame_id:
                    self._loading_frame = True
                    self._navigating_url = str(params.get("url", ""))
                    self._settled_event.clear()
            elif method == "Page.frameStartedLoading":
                fid = str(params.get("frameId", ""))
                if self._main_frame_id is None or fid == self._main_frame_id:
                    self._loading_frame = True
                    self._settled_event.clear()
            elif method == "Page.frameNavigated":
                frame = params.get("frame") or {}
                fid = str(frame.get("id", ""))
                nav_url = str(frame.get("url", ""))
                if nav_url and (self._main_frame_id is None or fid == self._main_frame_id):
                    host = urlparse(nav_url).netloc
                    if host:
                        self._origin_host = host
            elif method in ("Page.loadEventFired", "Page.frameStoppedLoading"):
                fid = str(params.get("frameId", ""))
                if method == "Page.loadEventFired" or self._main_frame_id is None or fid == self._main_frame_id:
                    self._loading_frame = False
                    self._navigating_url = ""
                    if not self._pending_net:
                        self._settled_event.set()
            elif method == "Network.requestWillBeSent":
                if params.get("type") in TRACKED_RESOURCE_TYPES:
                    req_url = str((params.get("request") or {}).get("url", ""))
                    if not self._origin_host or urlparse(req_url).netloc == self._origin_host:
                        self._pending_net[str(params["requestId"])] = time.perf_counter()
                        self._settled_event.clear()
            elif method == "Page.screencastFrame":
                session_id = params.get("sessionId")
                data_b64 = params.get("data")
                if data_b64:
                    raw_img = base64.b64decode(data_b64)
                    meta_ts = (params.get("metadata") or {}).get("timestamp")
                    frame_ts = float(meta_ts) if meta_ts is not None else time.time()
                    self._frame_seq += 1
                    self._frame_ts = frame_ts
                    self._frames.append((self._frame_seq, frame_ts, raw_img))
                    self._frame_event.set()
                if session_id is not None:
                    self._next_id += 1
                    await self._ws.send(
                        json.dumps(
                            {
                                "id": self._next_id,
                                "method": "Page.screencastFrameAck",
                                "params": {"sessionId": session_id},
                            }
                        )
                    )
            elif method in ("Network.loadingFinished", "Network.loadingFailed"):
                req_id = str(params.get("requestId", ""))
                self._pending_net.pop(req_id, None)
                if not self._pending_net and not self._loading_frame:
                    self._settled_event.set()

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        assert self._ws is not None
        self._next_id += 1
        cid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_cmds[cid] = fut
        await self._ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, timeout=timeout)

    async def navigate(self, url: str) -> None:
        self._origin_host = urlparse(url).netloc
        self._pending_net.clear()
        self._loading_frame = True
        self._navigating_url = url
        self._settled_event.clear()
        self._min_capture_seq = self._frame_seq
        self._frame_event.clear()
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
                if not self._pending_net and not self._loading_frame:
                    self._settled_event.set()
        if waited and not self._loading_frame:
            try:
                await asyncio.wait_for(
                    self.send(
                        "Runtime.evaluate",
                        {
                            "expression": "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))",
                            "awaitPromise": True,
                        },
                    ),
                    timeout=1.0,
                )
            except Exception:
                pass
        return waited

    async def _capture_screenshot_fallback(self) -> np.ndarray:
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        raw = base64.b64decode(res["data"])
        return np.asarray(Image.open(BytesIO(raw)).convert("RGB"))

    def latest_rgb_if_newer(self, since_seq: int) -> tuple[np.ndarray, int] | None:
        if not self.use_screencast or self._frame_seq <= since_seq or not self._frames:
            return None
        seq, _, raw_bytes = self._frames[-1]
        if seq == self._decoded_seq and self._decoded_rgb is not None:
            return self._decoded_rgb, seq
        rgb = np.asarray(Image.open(BytesIO(raw_bytes)).convert("RGB"))
        if rgb.shape != (self.height, self.width, 3):
            return None
        self._decoded_seq = seq
        self._decoded_rgb = rgb
        return rgb, seq

    async def capture_rgb(
        self,
        wait_fresh_s: float = 0.08,
        settle_anim_s: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.use_screencast:
            if self._frame_seq <= self._min_capture_seq or self._frame_ts < self._min_capture_ts:
                self._frame_event.clear()
                deadline = t0 + wait_fresh_s
                while self._frame_seq <= self._min_capture_seq or self._frame_ts < self._min_capture_ts:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    try:
                        await asyncio.wait_for(self._frame_event.wait(), timeout=rem)
                    except asyncio.TimeoutError:
                        break
                    self._frame_event.clear()
            if settle_anim_s > 0.0 and self._frames and not self._loading_frame:
                has_finite_anims = False
                try:
                    anim_res = await self.send(
                        "Runtime.evaluate",
                        {
                            "expression": (
                                "new Promise(r => requestAnimationFrame(() => setTimeout(() => {"
                                "  const n = document.getAnimations().filter(a => {"
                                "    if (a.playState !== 'running') return false;"
                                "    const timing = a.effect && a.effect.getTiming ? a.effect.getTiming() : null;"
                                "    if (timing && timing.iterations === Infinity) return false;"
                                "    const el = a.effect && a.effect.target;"
                                "    if (!el || !el.getBoundingClientRect) return false;"
                                "    const rc = el.getBoundingClientRect();"
                                "    return (rc.width * rc.height) >= 4000;"
                                "  }).length;"
                                "  r(n);"
                                "}, 0)))"
                            ),
                            "awaitPromise": True,
                            "returnByValue": True,
                        },
                        timeout=0.08,
                    )
                    n_anims = (anim_res.get("result") or {}).get("value")
                    has_finite_anims = bool(n_anims and int(n_anims) > 0)
                except Exception:
                    has_finite_anims = False
                if has_finite_anims:
                    settle_deadline = time.perf_counter() + settle_anim_s
                    last_seq = self._frames[-1][0]
                    last_bytes = self._frames[-1][2]
                    saw_change = False
                    stable_frames = 0
                    while True:
                        rem = settle_deadline - time.perf_counter()
                        if rem <= 0:
                            break
                        self._frame_event.clear()
                        if self._frames[-1][0] == last_seq:
                            try:
                                await asyncio.wait_for(self._frame_event.wait(), timeout=min(0.035, rem))
                            except asyncio.TimeoutError:
                                break
                        cur_seq, _, cur_bytes = self._frames[-1]
                        if cur_seq == last_seq:
                            break
                        last_seq = cur_seq
                        if cur_bytes != last_bytes:
                            saw_change = True
                            stable_frames = 0
                            last_bytes = cur_bytes
                        elif saw_change:
                            stable_frames += 1
                            if stable_frames >= 1:
                                break
            if self._frames:
                seq, _, raw_bytes = self._frames[-1]
                if seq == self._decoded_seq and self._decoded_rgb is not None:
                    return self._decoded_rgb, (time.perf_counter() - t0) * 1000.0
                rgb = np.asarray(Image.open(BytesIO(raw_bytes)).convert("RGB"))
                if rgb.shape == (self.height, self.width, 3):
                    self._decoded_seq = seq
                    self._decoded_rgb = rgb
                    return rgb, (time.perf_counter() - t0) * 1000.0
            rgb = await self._capture_screenshot_fallback()
            return rgb, (time.perf_counter() - t0) * 1000.0

        res = await self.send("Page.captureScreenshot", {"format": "png"})
        raw = base64.b64decode(res["data"])
        rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
        return rgb, (time.perf_counter() - t0) * 1000.0

    async def evaluate_json(self, expr: str) -> Any:
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return (res.get("result") or {}).get("value")

    async def _select_all_and_clear(self) -> None:
        await self.send(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65, "commands": ["selectAll"]},
        )
        await self.send(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65},
        )
        await self.send(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8},
        )
        await self.send(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8},
        )

    async def _try_select_by_text(self, text: str) -> bool:
        if not text or self._loading_frame:
            return False
        res = await self.evaluate_json(
            f"((q) => {{"
            f" const ae = document.activeElement;"
            f" if (!ae || ae.tagName !== 'SELECT') return false;"
            f" const ql = q.trim().toLowerCase();"
            f" const opts = Array.from(ae.options);"
            f" let idx = opts.findIndex(o => o.text.trim().toLowerCase() === ql || o.value.trim().toLowerCase() === ql);"
            f" if (idx < 0) idx = opts.findIndex(o => o.text.trim().toLowerCase().includes(ql));"
            f" if (idx < 0) return false;"
            f" const nextVal = opts[idx].value;"
            f" const desc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value');"
            f" if (desc && desc.set) desc.set.call(ae, nextVal); else ae.selectedIndex = idx;"
            f" ae.dispatchEvent(new Event('input', {{bubbles: true}}));"
            f" ae.dispatchEvent(new Event('change', {{bubbles: true}}));"
            f" return true;"
            f"}})({json.dumps(text)})"
        )
        return bool(res)

    async def _try_select_by_key(self, token: str) -> bool:
        tl = token.strip().lower()
        if not tl or self._loading_frame:
            return False
        res = await self.evaluate_json(
            f"((k) => {{"
            f" const ae = document.activeElement;"
            f" if (!ae || ae.tagName !== 'SELECT') return false;"
            f" const n = ae.options.length; if (!n) return false;"
            f" const selId = ae.id, selName = ae.name, selCls = ae.className;"
            f" let idx = ae.selectedIndex;"
            f" if (k === 'down' || k === 'arrowdown') idx = Math.min(n - 1, idx + 1);"
            f" else if (k === 'up' || k === 'arrowup') idx = Math.max(0, idx - 1);"
            f" else if (k === 'home') idx = 0;"
            f" else if (k === 'end') idx = n - 1;"
            f" else if (k.length === 1) {{"
            f"   let found = -1;"
            f"   for (let off = 1; off <= n; off++) {{"
            f"     const j = (Math.max(0, idx) + off) % n;"
            f"     if (ae.options[j].text.trim().toLowerCase().startsWith(k)) {{ found = j; break; }}"
            f"   }}"
            f"   if (found < 0) return false;"
            f"   idx = found;"
            f" }} else return false;"
            f" if (idx !== ae.selectedIndex) {{"
            f"   const nextVal = ae.options[idx].value;"
            f"   const desc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value');"
            f"   if (desc && desc.set) desc.set.call(ae, nextVal); else ae.selectedIndex = idx;"
            f"   ae.dispatchEvent(new Event('input', {{bubbles: true}}));"
            f"   ae.dispatchEvent(new Event('change', {{bubbles: true}}));"
            f"   if (document.activeElement !== ae) {{"
            f"     const next = ae.isConnected ? ae : ("
            f"       (selId && document.getElementById(selId)) ||"
            f"       (selName && document.querySelector(`select[name=\"${{selName}}\"]`)) ||"
            f"       (selCls && Array.from(document.querySelectorAll('select')).find(s => s.className === selCls))"
            f"     );"
            f"     if (next) next.focus();"
            f"   }}"
            f" }}"
            f" return true;"
            f"}})({json.dumps(tl)})"
        )
        return bool(res)

    async def _dispatch_single_key(self, token: str, modifiers: int = 0) -> None:
        raw = token.strip()
        if not raw:
            return
        if modifiers == 0 and await self._try_select_by_key(raw):
            return
        tl = raw.lower()
        vk_map: dict[str, tuple[str, str, int, str]] = {
            "return": ("Enter", "Enter", 13, "\r"),
            "enter": ("Enter", "Enter", 13, "\r"),
            "escape": ("Escape", "Escape", 27, ""),
            "esc": ("Escape", "Escape", 27, ""),
            "tab": ("Tab", "Tab", 9, ""),
            "space": (" ", "Space", 32, " "),
            " ": (" ", "Space", 32, " "),
            "backspace": ("Backspace", "Backspace", 8, ""),
            "delete": ("Delete", "Delete", 46, ""),
            "pagedown": ("PageDown", "PageDown", 34, ""),
            "pageup": ("PageUp", "PageUp", 33, ""),
            "home": ("Home", "Home", 36, ""),
            "end": ("End", "End", 35, ""),
            "down": ("ArrowDown", "ArrowDown", 40, ""),
            "arrowdown": ("ArrowDown", "ArrowDown", 40, ""),
            "up": ("ArrowUp", "ArrowUp", 38, ""),
            "arrowup": ("ArrowUp", "ArrowUp", 38, ""),
            "left": ("ArrowLeft", "ArrowLeft", 37, ""),
            "arrowleft": ("ArrowLeft", "ArrowLeft", 37, ""),
            "right": ("ArrowRight", "ArrowRight", 39, ""),
            "arrowright": ("ArrowRight", "ArrowRight", 39, ""),
        }
        if tl in vk_map:
            k_name, k_code, vk, txt = vk_map[tl]
        elif len(raw) == 1:
            k_name = raw
            k_code = f"Key{raw.upper()}" if raw.isalpha() else (f"Digit{raw}" if raw.isdigit() else raw)
            vk = ord(raw.upper()) if raw.isascii() else 0
            txt = raw if modifiers in (0, 8) else ""
        else:
            k_name, k_code, vk, txt = raw, raw, 0, ""

        ev_down: dict[str, Any] = {"type": "keyDown", "key": k_name, "code": k_code, "modifiers": modifiers}
        ev_up: dict[str, Any] = {"type": "keyUp", "key": k_name, "code": k_code, "modifiers": modifiers}
        if vk:
            ev_down["windowsVirtualKeyCode"] = vk
            ev_up["windowsVirtualKeyCode"] = vk
        if txt:
            ev_down["text"] = txt
            ev_down["unmodifiedText"] = txt
        await self.send("Input.dispatchKeyEvent", ev_down)
        await self.send("Input.dispatchKeyEvent", ev_up)

    async def _attach_new_popup_if_any(self, before_tabs: set[str]) -> bool:
        pages = self._list_page_targets()
        new_pages = [p for p in pages if str(p["id"]) not in before_tabs]
        if not new_pages:
            return False
        target = new_pages[-1]
        tid = str(target["id"])
        await self.send("Target.activateTarget", {"targetId": tid})
        await self._attach_target(tid, str(target["webSocketDebuggerUrl"]), page_url=str(target.get("url", "")))
        await self.wait_cdp_settled(timeout_s=2.0)
        return True

    async def execute_action(self, act: dict[str, Any], check_popups: bool = True) -> float:
        t0 = time.perf_counter()
        kind = str(act.get("action", "wait"))
        if kind != "wait":
            self._min_capture_seq = self._frame_seq
            self._frame_event.clear()
        before_tabs = set(self._tab_order) if (check_popups and kind in ("left_click", "double_click", "triple_click", "key", "type", "type_at")) else set()
        x = int(act.get("x", 0))
        y = int(act.get("y", 0))
        if kind in ("left_click", "double_click", "triple_click", "right_click"):
            clicks = 3 if kind == "triple_click" else (2 if kind == "double_click" else 1)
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
        elif kind == "hover":
            await self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            await asyncio.sleep(0.03)
        elif kind == "drag":
            ex = int(act.get("end_x", x))
            ey = int(act.get("end_y", y))
            await self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            await self.send(
                "Input.dispatchMouseEvent",
                {"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1},
            )
            steps = 10
            for i in range(1, steps + 1):
                t = i / steps
                mx = int(round(x + (ex - x) * t))
                my = int(round(y + (ey - y) * t))
                await self.send(
                    "Input.dispatchMouseEvent",
                    {"type": "mouseMoved", "x": mx, "y": my, "button": "left", "buttons": 1},
                )
                await asyncio.sleep(0.008)
            await self.send(
                "Input.dispatchMouseEvent",
                {"type": "mouseReleased", "x": ex, "y": ey, "button": "left", "buttons": 0, "clickCount": 1},
            )
        elif kind in ("type_at", "type"):
            if kind == "type_at":
                await asyncio.gather(
                    self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}),
                    self.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
                    self.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
                )
            text = str(act.get("text", ""))
            if not await self._try_select_by_text(text):
                if act.get("replace"):
                    await self._select_all_and_clear()
                if text:
                    await self.send("Input.insertText", {"text": text})
                if act.get("submit"):
                    await self._dispatch_single_key("Enter")
        elif kind == "goto":
            raw_url = str(act.get("url") or act.get("text") or "").strip()
            if raw_url:
                if "://" not in raw_url:
                    raw_url = f"https://{raw_url}"
                await self.navigate(raw_url)
        elif kind == "go_back":
            if self._loading_frame:
                await self.send("Page.stopLoading")
                self._loading_frame = False
                self._navigating_url = ""
                if not self._pending_net:
                    self._settled_event.set()
            else:
                hist = await self.send("Page.getNavigationHistory")
                idx = int(hist.get("currentIndex", 0))
                entries = hist.get("entries") or []
                if idx > 0 and idx - 1 < len(entries):
                    await self.send("Page.navigateToHistoryEntry", {"entryId": entries[idx - 1]["id"]})
            await self.wait_cdp_settled(timeout_s=2.0)
        elif kind == "key":
            raw_key = str(act.get("key", "")).strip()
            combo = raw_key.lower()
            if combo in ("ctrl+tab", "control+tab", "cmd+shift+]"):
                await self.switch_tab(delta=1)
            elif combo in ("ctrl+shift+tab", "control+shift+tab", "cmd+shift+["):
                await self.switch_tab(delta=-1)
            elif len(combo) >= 5 and combo[:-1] in ("cmd+", "ctrl+", "alt+", "meta+", "super+") and combo[-1].isdigit():
                await self.switch_tab(index_1based=int(combo[-1]))
            elif combo in ("cmd+a", "ctrl+a", "control+a", "meta+a"):
                await self.send(
                    "Input.dispatchKeyEvent",
                    {"type": "keyDown", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65, "commands": ["selectAll"]},
                )
                await self.send(
                    "Input.dispatchKeyEvent",
                    {"type": "keyUp", "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65},
                )
            elif raw_key:
                mod_bits = {
                    "alt": 1, "opt": 1, "option": 1,
                    "ctrl": 2, "control": 2,
                    "meta": 4, "cmd": 4, "command": 4, "super": 4,
                    "shift": 8,
                }
                parts = [p.strip() for p in raw_key.split("+") if p.strip()]
                if len(parts) > 1 and all(p.lower() in mod_bits for p in parts[:-1]):
                    mask = 0
                    for p in parts[:-1]:
                        mask |= mod_bits[p.lower()]
                    await self._dispatch_single_key(parts[-1], modifiers=mask)
                elif "+" not in raw_key and " " in raw_key:
                    for tok in raw_key.split():
                        await self._dispatch_single_key(tok)
                else:
                    for part in parts:
                        await self._dispatch_single_key(part)
        elif kind == "scroll":
            dx = int(act.get("scroll_dx", 0))
            dy = int(act.get("scroll_dy", 0))
            if 0 < abs(dy) <= 20:
                dy *= 40
            if 0 < abs(dx) <= 20:
                dx *= 40
            await self.send("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x or 640, "y": y or 360, "deltaX": dx, "deltaY": -dy})
            await asyncio.sleep(0.025)
        elif kind == "wait":
            wait_s = float(act.get("wait_s") or 0.15)
            await asyncio.sleep(min(max(wait_s, 0.1), 5.0))
        if kind != "wait":
            post_input_ts = time.time()
            self._min_capture_ts = post_input_ts
            if self.use_screencast and not self._loading_frame:
                try:
                    res = await self.send(
                        "Runtime.evaluate",
                        {
                            "expression": (
                                "new Promise(r => requestAnimationFrame(() => {"
                                "  const t1 = Date.now() / 1000.0;"
                                "  requestAnimationFrame(() => r(t1));"
                                "}))"
                            ),
                            "awaitPromise": True,
                            "returnByValue": True,
                        },
                        timeout=0.06,
                    )
                    raf1_ts = (res.get("result") or {}).get("value")
                    if raf1_ts is not None and (self._frame_seq - self._min_capture_seq) >= 2:
                        self._min_capture_ts = float(raf1_ts)
                except Exception:
                    pass
        if before_tabs:
            await self._attach_new_popup_if_any(before_tabs)
        for sub in act.get("extra_actions") or []:
            await asyncio.sleep(0.012)
            await self.execute_action({**sub, "extra_actions": []}, check_popups=check_popups)
        return (time.perf_counter() - t0) * 1000.0


async def run_stream_benchmark(
    args: argparse.Namespace,
    target_url: str,
    instruction: str,
    extra_tab_urls: list[str] | None = None,
) -> dict[str, Any]:
    browser = CDPBrowser(width=args.width, height=args.height)
    await browser.start()
    try:
        await browser.navigate(target_url)
        for extra_url in extra_tab_urls or []:
            await browser.open_tab(extra_url)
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
                        "rollover_token_limit": 48_000,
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
            preemptions = 0
            next_frame_id = 0
            final_result = ""
            cap_ms_list: list[float] = []
            diff_pack_ms_list: list[float] = []
            wire_server_ms_list: list[float] = []
            ttft_ms_list: list[float] = []
            decode_ms_list: list[float] = []
            exec_ms_list: list[float] = []
            e2e_step_ms_list: list[float] = []
            dirty_ratios: list[float] = []
            t_run_start = time.perf_counter()
            trace_rows: list[dict[str, Any]] = []

            for step_idx in range(args.max_steps):
                s0 = time.perf_counter()
                if args.task == "moving_target":
                    mt_now = await browser.evaluate_json("window.__PINEAPPLE_METRICS__")
                    if mt_now and mt_now.get("done"):
                        break
                else:
                    settle_budget = 1.5 if args.task in ("workflow", "error_recovery") else 0.45
                    await browser.wait_cdp_settled(timeout_s=settle_budget)
                    if args.task != "url":
                        state_now = await browser.evaluate_json("window.__WORKFLOW_STATE__ || window.__TASK_STATE__")
                        if state_now and state_now.get("spinner_visible"):
                            spinner_turns += 1
                        if state_now and state_now.get("done"):
                            break

                settle_anim = 0.0 if (args.task == "moving_target" or args.stateless or step_idx == 0) else 0.18
                env_text = ""
                if args.task != "moving_target" and not args.stateless:
                    (rgb, cap_ms), env_text = await asyncio.gather(
                        browser.capture_rgb(settle_anim_s=settle_anim),
                        browser.get_env_state(),
                    )
                    cap_ms_list.append(cap_ms)
                    await ws.send(pack_json_msg(MSG_ENV_STATE, {"state": env_text}))
                else:
                    rgb, cap_ms = await browser.capture_rgb(settle_anim_s=settle_anim)
                    cap_ms_list.append(cap_ms)

                d0 = time.perf_counter()
                frame_id = next_frame_id
                next_frame_id += 1
                sent_seq = browser._frame_seq
                coords, tiles, dirty_ratio = compute_dirty_tiles(prev_rgb, rgb, tile_size=args.tile_size)
                dirty_ratios.append(dirty_ratio)
                pkt, pkt_kind = pack_frame(
                    frame_id,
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
                diff_pack_ms = (time.perf_counter() - d0) * 1000.0
                diff_pack_ms_list.append(diff_pack_ms)
                bytes_sent += len(pkt)
                prev_rgb = rgb

                r0 = time.perf_counter()
                await ws.send(pkt)
                allow_preempt = args.task != "moving_target" and not args.stateless and browser.use_screencast
                preempts_this_step = 0
                act: dict[str, Any]
                if not allow_preempt:
                    while True:
                        resp_type, cand = unpack_msg(bytes(await ws.recv()))
                        assert resp_type == MSG_ACTION
                        if int(cand.get("frame_id", frame_id)) == frame_id:
                            act = cand
                            break
                else:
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
                            if preempts_this_step < 2 and (time.perf_counter() - r0) >= 0.25:
                                newer = browser.latest_rgb_if_newer(sent_seq)
                                if newer is not None:
                                    live_rgb, live_seq = newer
                                    _, _, jump = compute_dirty_tiles(rgb, live_rgb, tile_size=args.tile_size)
                                    if jump >= 0.25:
                                        await asyncio.sleep(0.04)
                                        newer2 = browser.latest_rgb_if_newer(live_seq)
                                        if newer2 is not None:
                                            live_rgb, live_seq = newer2
                                        coords, tiles, dirty_ratio = compute_dirty_tiles(
                                            prev_rgb, live_rgb, tile_size=args.tile_size
                                        )
                                        await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                                        env_text = await browser.get_env_state()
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
                                        )
                                        if pkt_kind == "full_jpeg":
                                            full_frame_packets += 1
                                        else:
                                            tile_delta_packets += 1
                                        bytes_sent += len(pkt)
                                        rgb, prev_rgb, sent_seq = live_rgb, live_rgb, live_seq
                                        r0 = time.perf_counter()
                                        await ws.send(pkt)
                                        preempts_this_step += 1
                                        preemptions += 1
                    finally:
                        if not recv_task.done():
                            recv_task.cancel()
                            try:
                                await recv_task
                            except asyncio.CancelledError:
                                pass
                wire_ms = (time.perf_counter() - r0) * 1000.0
                wire_server_ms_list.append(wire_ms)
                ttft_ms_list.append(float(act.get("ttft_ms", 0.0)))
                decode_ms_list.append(float(act.get("decode_ms", 0.0)))
                if act.get("thinking_used"):
                    s2_steps += 1
                else:
                    s1_steps += 1

                exec_ms = 0.0
                if not act.get("done"):
                    exec_ms = await browser.execute_action(
                        act,
                        check_popups=(args.task != "moving_target" and not args.stateless),
                    )
                    exec_ms_list.append(exec_ms)
                    await asyncio.sleep(0.005)
                elif act.get("result"):
                    final_result = str(act.get("result"))

                step_ms = (time.perf_counter() - s0) * 1000.0
                e2e_step_ms_list.append(step_ms)
                frame_file = ""
                if getattr(args, "frames_dir", None):
                    args.frames_dir.mkdir(parents=True, exist_ok=True)
                    f_path = args.frames_dir / f"step_{step_idx:03d}.png"
                    Image.fromarray(rgb).save(f_path)
                    frame_file = f_path.name
                if getattr(args, "trace_out", None):
                    trace_rows.append(
                        {
                            "step": step_idx,
                            "frame_file": frame_file,
                            "instruction": instruction,
                            "env_state": env_text,
                            "packet_type": pkt_kind,
                            "packet_bytes": len(pkt),
                            "dirty_tiles": len(coords),
                            "dirty_ratio": round(dirty_ratio, 4),
                            "capture_ms": round(cap_ms, 2),
                            "diff_pack_ms": round(diff_pack_ms, 2),
                            "wire_plus_server_ms": round(wire_ms, 2),
                            "ttft_ms": act.get("ttft_ms"),
                            "decode_ms": act.get("decode_ms"),
                            "exec_ms": round(exec_ms, 2),
                            "e2e_step_ms": round(step_ms, 2),
                            "model_used": act.get("model_used"),
                            "thinking_used": act.get("thinking_used"),
                            "escalation_reason": act.get("escalation_reason"),
                            "revisit_count": act.get("revisit_count"),
                            "action_entropy": act.get("action_entropy"),
                            "min_top1_prob": act.get("min_top1_prob"),
                            "action": act.get("action"),
                            "norm_xy": [act.get("norm_x"), act.get("norm_y")],
                            "xy": [act.get("x"), act.get("y")],
                            "end_xy": [act.get("end_x"), act.get("end_y")],
                            "text": act.get("text"),
                            "replace": act.get("replace"),
                            "key": act.get("key"),
                            "scroll_dy": act.get("scroll_dy"),
                            "raw_output": act.get("raw_output"),
                            "raw_error": act.get("raw_error"),
                            "reasoning": act.get("reasoning"),
                        }
                    )
                if act.get("done"):
                    break

            if getattr(args, "trace_out", None):
                args.trace_out.parent.mkdir(parents=True, exist_ok=True)
                with args.trace_out.open("w", encoding="utf-8") as tf:
                    for row in trace_rows:
                        tf.write(json.dumps(row) + "\n")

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
            if browser._loading_frame:
                dom_metrics = {"navigating_url": browser._navigating_url, "page_text": ""}
            else:
                dom_metrics = await browser.evaluate_json(
                    "window.__PINEAPPLE_METRICS__ || window.__WORKFLOW_STATE__ || window.__TASK_STATE__ || {page_text: (document.body && document.body.innerText || '').slice(0, 600)}"
                )
            return {
                "mode": "pineapple_stream",
                "task": args.task,
                "url": target_url,
                "session_id": ready["session_id"],
                "steps": len(e2e_step_ms_list),
                "s1_steps": s1_steps,
                "s2_steps": s2_steps,
                "preemptions": preemptions,
                "result": final_result,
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
            res = await backend.step(sid, rgb, step_idx, False)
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
        await backend.close()
        await browser.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stream", "turnbased"], default="stream")
    parser.add_argument(
        "--task",
        choices=["moving_target", "workflow", "multi_tab", "scroll_hover", "drag_slider", "error_recovery", "url"],
        default="moving_target",
    )
    parser.add_argument("--url", default="")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--server-url", default="ws://127.0.0.1:8765")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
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
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--trace-out", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    http_srv = None
    extra_tabs: list[str] = []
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
            elif args.task == "workflow":
                url = f"{base_http}/workflow_app.html"
                instruction = (
                    "Search for 'Phoenix', click Edit on order ORD-204 (Phoenix Cloud), "
                    "select Approved, click Save Changes, and once the green SAVED banner appears call terminate with status success."
                )
            elif args.task == "multi_tab":
                url = f"{base_http}/multi_tab_source.html"
                extra_tabs = [f"{base_http}/multi_tab_form.html"]
                instruction = (
                    "Switch to the Billing Ledger tab (ctrl+tab) to read the Reference Code and Total Due USD, "
                    "then switch back to the Reconciliation Form tab, replace the pre-filled values in both inputs, "
                    "click Submit Reconciliation, and once the green RECONCILED banner appears call terminate with status success."
                )
            elif args.task == "scroll_hover":
                url = f"{base_http}/long_scroll_hover.html"
                instruction = (
                    "Scroll down the fleet table to find node prod-eu-west-34 (Degraded), hover over its Actions menu "
                    "to reveal Restart Node, click Restart Node, and once the green RESTARTED banner appears call terminate with status success."
                )
            elif args.task == "drag_slider":
                url = f"{base_http}/drag_slider.html"
                instruction = (
                    "Drag the 'Deploy v2.4' card from the To Do column into the Done column, drag the Canary Traffic slider thumb to 75%, "
                    "and once the green BOARD UPDATED banner appears call terminate with status success."
                )
            else:
                url = f"{base_http}/error_recovery_form.html"
                instruction = (
                    "Submit the priority ticket form. If a validation error appears, read the exact requirements, "
                    "update Ticket Code and Escalation Note accordingly, resubmit, click Confirm & Send in the modal, "
                    "and once the green ESCALATED banner appears call terminate with status success."
                )

        if args.mode == "stream":
            result = asyncio.run(run_stream_benchmark(args, url, instruction, extra_tab_urls=extra_tabs))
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
