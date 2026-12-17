import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import threading
import time

import websockets

from pineapple.backend import ActionResult
from pineapple.clients.browser import CDPBrowser, run_stream_benchmark, start_target_http_server
from pineapple.server import PineappleServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cdp_screencast_select_popup_and_nav() -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            if self.path == "/popup":
                self.wfile.write(b"<!doctype html><html><body><h1>POPUP_LANDED</h1></body></html>")
            else:
                self.wfile.write(
                    b'<!doctype html><html><body>'
                    b'<select id="sort"><option value="a">Alpha</option><option value="b">Beta</option><option value="c">Price High</option></select>'
                    b'<div id="out">a</div>'
                    b'<a id="pop" href="/popup" target="_blank" style="display:inline-block;padding:24px;background:#ddd">POP</a>'
                    b'<script>document.getElementById("sort").addEventListener("change", e => { document.getElementById("out").innerText = e.target.value; });</script>'
                    b'</body></html>'
                )

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        b = CDPBrowser(1280, 720, use_screencast=True)
        await b.start()
        try:
            await b.navigate(f"http://127.0.0.1:{port}/")
            rgb, _ = await b.capture_rgb()
            assert rgb.shape == (720, 1280, 3)

            sbox = await b.evaluate_json(
                "(() => { const r = document.querySelector('#sort').getBoundingClientRect(); return {x:Math.round((r.left+r.right)/2), y:Math.round((r.top+r.bottom)/2)}; })()"
            )
            await b.execute_action({"action": "left_click", "x": sbox["x"], "y": sbox["y"]})
            env = await b.get_env_state()
            assert "Price High" in env

            await b.execute_action({"action": "key", "key": "Down+Down"})
            assert await b.evaluate_json("document.getElementById('out').innerText") == "c"

            await b.execute_action({"action": "type", "text": "Beta"})
            assert await b.evaluate_json("document.getElementById('out').innerText") == "b"

            pbox = await b.evaluate_json(
                "(() => { const r = document.querySelector('#pop').getBoundingClientRect(); return {x:Math.round((r.left+r.right)/2), y:Math.round((r.top+r.bottom)/2)}; })()"
            )
            await b.execute_action({"action": "left_click", "x": pbox["x"], "y": pbox["y"]})
            assert "POPUP_LANDED" in await b.evaluate_json("document.body.innerText")

            await b.execute_action({"action": "goto", "url": f"http://127.0.0.1:{port}/"})
            await b.execute_action({"action": "goto", "url": f"http://127.0.0.1:{port}/popup"})
            await b.execute_action({"action": "go_back"})
            assert "POP" in await b.evaluate_json("document.body.innerText")
        finally:
            await b.close()
            srv.shutdown()

    asyncio.run(run())


def test_stalled_navigation_reports_loading_without_blocking() -> None:
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/stall":
                release.wait(timeout=10.0)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b'<!doctype html><html><body>'
                b'<a id="hang" href="/stall" style="display:inline-block;padding:40px;background:#ddd">STALL</a>'
                b'</body></html>'
            )

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        b = CDPBrowser(1280, 720, use_screencast=True)
        await b.start()
        try:
            await b.navigate(f"http://127.0.0.1:{port}/")
            box = await b.evaluate_json(
                "(() => { const r = document.querySelector('#hang').getBoundingClientRect(); return {x:Math.round((r.left+r.right)/2), y:Math.round((r.top+r.bottom)/2)}; })()"
            )
            await b.execute_action({"action": "left_click", "x": box["x"], "y": box["y"]})
            deadline = time.perf_counter() + 1.0
            while not b._loading_frame and time.perf_counter() < deadline:
                await asyncio.sleep(0.01)
            assert b._loading_frame is True
            await b.wait_cdp_settled(timeout_s=0.35)
            assert b._loading_frame is True
            assert "/stall" in b._navigating_url

            t0 = time.perf_counter()
            env = await b.get_env_state()
            env_ms = (time.perf_counter() - t0) * 1000.0
            assert "Status: navigating" in env and "/stall" in env
            assert env_ms < 250.0, f"get_env_state blocked for {env_ms:.1f}ms during navigation"

            await b.execute_action({"action": "go_back"})
            assert b._loading_frame is False
            assert await b.evaluate_json("1 + 1") == 2
        finally:
            release.set()
            await b.close()
            srv.shutdown()

    asyncio.run(run())


def test_capture_rgb_settles_css_popover_animation() -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b'<!doctype html><html><body style="margin:0;background:#fff">'
                b'<button id="btn" style="width:120px;height:40px">Open</button>'
                b'<div id="pop" style="width:300px;height:300px;background:#dc2626;opacity:0;transition:opacity 110ms linear"></div>'
                b'<script>document.getElementById("btn").onclick = () => { requestAnimationFrame(() => { document.getElementById("pop").style.opacity = "1"; }); };</script>'
                b'</body></html>'
            )

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        b = CDPBrowser(1280, 720, use_screencast=True)
        await b.start()
        try:
            await b.navigate(f"http://127.0.0.1:{port}/")
            await b.capture_rgb()
            await b.execute_action({"action": "left_click", "x": 60, "y": 20})
            rgb, _ = await b.capture_rgb(settle_anim_s=0.22)
            patch = rgb[80:280, 20:220]
            assert float(patch[:, :, 0].mean()) > 180 and float(patch[:, :, 1].mean()) < 90
        finally:
            await b.close()
            srv.shutdown()

    asyncio.run(run())


def test_capture_rgb_ignores_pre_click_frames_during_continuous_animation() -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b'<!doctype html><html><body style="margin:0;background:#1e40af">'
                b'<div id="t" style="position:fixed;left:100px;top:100px;width:120px;height:120px;background:#ef4444"></div>'
                b'<canvas id="ad" width="400" height="80" style="position:fixed;left:0;bottom:0"></canvas>'
                b'<script>'
                b'const ctx = document.getElementById("ad").getContext("2d"); let f = 0;'
                b'function tick() { f++; ctx.fillStyle = f % 2 ? "#10b981" : "#f59e0b"; ctx.fillRect(0,0,400,80); requestAnimationFrame(tick); }'
                b'requestAnimationFrame(tick);'
                b'let pos = 0; const xs = [100, 700];'
                b'document.getElementById("t").onmousedown = () => { pos = 1 - pos; document.getElementById("t").style.left = xs[pos] + "px"; };'
                b'</script></body></html>'
            )

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        b = CDPBrowser(1280, 720, use_screencast=True)
        await b.start()
        try:
            await b.navigate(f"http://127.0.0.1:{port}/")
            await b.capture_rgb()
            xs = [100, 700]
            pos = 0
            for _ in range(8):
                cx = xs[pos] + 60
                await b.execute_action({"action": "left_click", "x": cx, "y": 160})
                rgb, _ = await b.capture_rgb(wait_fresh_s=0.12)
                pos = 1 - pos
                nx = xs[pos]
                patch = rgb[110:210, nx + 10 : nx + 110]
                assert float(patch[:, :, 0].mean()) > 180 and float(patch[:, :, 2].mean()) < 100
        finally:
            await b.close()
            srv.shutdown()

    asyncio.run(run())


def test_browser_e2e_preemption_and_workflow_settle() -> None:
    html = (
        b'<!doctype html><html><body style="margin:0;background:#fff;width:100vw;height:100vh;">'
        b"<script>setTimeout(() => { document.body.style.background = '#dc2626'; }, 320);</script>"
        b"</body></html>"
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html)

    class SlowWhiteFastRed:
        def __init__(self) -> None:
            self.cancelled = 0

        def open_session(self, sid, cfg) -> None:
            pass

        def close_session(self, sid) -> None:
            pass

        async def close(self) -> None:
            pass

        async def step(self, sid, rgb, frame_id, force_thinking=False, env_state="") -> ActionResult:
            is_red = float(rgb[:, :, 0].mean()) > 180 and float(rgb[:, :, 1].mean()) < 100
            if not is_red:
                try:
                    await asyncio.sleep(2.5)
                except asyncio.CancelledError:
                    self.cancelled += 1
                    raise
                return ActionResult(frame_id=frame_id, action="wait")
            await asyncio.sleep(0.02)
            return ActionResult(frame_id=frame_id, action="terminate", done=True, status="success", result="RED_OK")

    hp, wp = _free_port(), _free_port()
    psrv = ThreadingHTTPServer(("127.0.0.1", hp), Handler)
    threading.Thread(target=psrv.serve_forever, daemon=True).start()

    async def run() -> None:
        be = SlowWhiteFastRed()
        srv = PineappleServer(be)
        async with websockets.serve(srv.handle_client, "127.0.0.1", wp, max_size=16 * 1024 * 1024):
            args = argparse.Namespace(
                task="url",
                server_url=f"ws://127.0.0.1:{wp}",
                width=1280,
                height=720,
                tile_size=32,
                action_format="tool",
                thinking=False,
                stateless=False,
                max_steps=5,
                idle_check_s=0.0,
                screenshot_out=None,
                trace_out=None,
            )
            rep = await run_stream_benchmark(args, f"http://127.0.0.1:{hp}/", "Finish when red")
            assert rep["preemptions"] >= 1 and be.cancelled >= 1
            assert rep["result"] == "RED_OK" and rep["wall_s"] < 2.0
        psrv.shutdown()

        wsrv, base = start_target_http_server(search_delay_s=0.3, save_delay_s=0.1)
        b = CDPBrowser(1280, 720, use_screencast=True)
        await b.start()
        try:
            await b.navigate(f"{base}/workflow_app.html")
            r_in = await b.evaluate_json(
                "(() => { const r = document.querySelector('#search-input').getBoundingClientRect(); return {x:Math.round((r.left+r.right)/2), y:Math.round((r.top+r.bottom)/2)}; })()"
            )
            r_btn = await b.evaluate_json(
                "(() => { const r = document.querySelector('#search-btn').getBoundingClientRect(); return {x:Math.round((r.left+r.right)/2), y:Math.round((r.top+r.bottom)/2)}; })()"
            )
            await b.execute_action(
                {
                    "action": "type_at",
                    "x": r_in["x"],
                    "y": r_in["y"],
                    "text": "Phoenix",
                    "extra_actions": [{"action": "left_click", "x": r_btn["x"], "y": r_btn["y"]}],
                }
            )
            await asyncio.sleep(0.02)
            waited = await b.wait_cdp_settled(timeout_s=2.0)
            st = await b.evaluate_json("window.__WORKFLOW_STATE__")
            assert waited and st["searched"] is True and st["spinner_visible"] is False, (waited, st)
        finally:
            await b.close()
            wsrv.shutdown()

    asyncio.run(run())
