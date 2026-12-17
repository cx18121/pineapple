import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time

import numpy as np
import websockets

from pineapple.backend import (
    SessionConfig,
    VLLMBackend,
    _VLLMSession,
    build_computer_use_tool,
    build_stateful_prompt_text,
    effective_repeat_streak,
    format_compact_call,
    parse_action_args,
    parse_compact_action,
    select_escalation_reason,
)
from pineapple.protocol import (
    MSG_ACTION,
    MSG_INTERRUPT,
    MSG_OPEN,
    MSG_READY,
    pack_frame,
    pack_json_msg,
    unpack_msg,
)
from pineapple.server import PineappleServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_tool_schema_and_action_parsing() -> None:
    mac_props = build_computer_use_tool("macos")["function"]["parameters"]["properties"]
    web_props = build_computer_use_tool("browser")["function"]["parameters"]["properties"]
    assert "open_app" in mac_props["action"]["enum"] and "goto" not in mac_props["action"]["enum"]
    assert "goto" in web_props["action"]["enum"] and "go_back" in web_props["action"]["enum"]
    assert "result" in web_props

    act = parse_action_args({"action": "type", "text": "hello", "submit": "false", "replace": "true"}, 1280, 720, 3)
    assert act.submit is False and act.replace is True

    term = parse_action_args({"action": "terminate", "status": "success", "result": "£12.29"}, 1280, 720, 4)
    assert term.done and term.result == "£12.29"

    quoted_key = parse_compact_action('key("ArrowDown")', 1280, 720, 5)
    assert quoted_key is not None and quoted_key.action == "key" and quoted_key.key == "ArrowDown"

    chained = parse_compact_action(
        'click(500,262); type("a; b",replace=1,submit=1); app("Helium")', 1280, 720, 6
    )
    assert chained is not None and chained.action == "left_click" and chained.x == 640
    assert len(chained.extra_actions) == 2
    assert chained.extra_actions[0]["action"] == "type" and chained.extra_actions[0]["text"] == "a; b"
    assert chained.extra_actions[0]["replace"] is True and chained.extra_actions[0]["submit"] is True
    assert chained.extra_actions[1]["action"] == "open_app" and chained.extra_actions[1]["app"] == "Helium"

    done_act = parse_compact_action('done("The Girl You Lost - £12.29")', 1280, 720, 7)
    assert done_act is not None and done_act.done and done_act.result == "The Girl You Lost - £12.29"

    assert format_compact_call({"action": "left_click", "coordinate": [500, 315]}) == "click(500,315)"
    assert format_compact_call({"action": "left_click", "coordinate": [1, 484, 500]}) == "click(@1:484,500)"
    assert format_compact_call({"action": "type", "text": "vllm", "submit": True}) == 'type("vllm",enter=1)'
    assert format_compact_call({"action": "scroll", "coordinate": [500, 500], "pixels": -500}) == 'scroll(500,500,"down",5)'
    assert format_compact_call({"action": "scroll", "coordinate": [500, 500], "pixels": 300}) == 'scroll(500,500,"up",3)'
    assert format_compact_call({"action": "terminate", "result": "ok"}) == 'done("ok")'
    assert format_compact_call({"action": "terminate", "status": "failure", "result": "blocked"}) == 'fail("blocked")'

    # Universal orthogonal point syntax: click(r, x, y) with 3 bare args is rejected;
    # @r:x,y works across ALL pointer verbs (click, dbl, triple, rclick, hover, drag, scroll).
    from pineapple.pframe import RegionBox

    reg1 = RegionBox(region_id=1, x0=960, y0=96, x1=1152, y1=224, nx0=750, ny0=133, nx1=900, ny1=311)
    assert parse_compact_action("click(1,966,38)", 1280, 720, 8, regions=[reg1]) is None
    at_click = parse_compact_action("click(@1:500,500)", 1280, 720, 9, regions=[reg1])
    assert at_click is not None and at_click.action == "left_click" and at_click.x == 1056 and at_click.y == 160
    at_global = parse_compact_action("click(@0:500,500)", 1280, 720, 9, regions=[reg1])
    assert at_global is not None and at_global.action == "left_click" and at_global.x == 640 and at_global.y == 360
    spaced_key = parse_compact_action('key("cmd + n")', 1280, 720, 10)
    assert spaced_key is not None and spaced_key.action == "key" and spaced_key.key == "cmd+n"
    punct_key = parse_compact_action('key("cmd+,")', 1280, 720, 10)
    assert punct_key is not None and punct_key.action == "key" and punct_key.key == "cmd+,"
    tr_act = parse_compact_action("triple(@1:500,500)", 1280, 720, 11, regions=[reg1])
    assert tr_act is not None and tr_act.action == "triple_click" and tr_act.x == 1056 and tr_act.y == 160
    dg_act = parse_compact_action("drag(@1:0,500, @0:500,500)", 1280, 720, 12, regions=[reg1])
    assert dg_act is not None and dg_act.action == "drag" and dg_act.x == 960 and dg_act.end_x == 640
    import re
    from pineapple.backend import COMPACT_ACTION_REGEX
    for valid_call in (
        "click(500,312)",
        "click(@1:500,312)",
        "click(@0:966,36)",
        "dbl(100,200)",
        "triple(@1:400,500)",
        "rclick(300,400)",
        "drag(@1:100,200,@0:800,400)",
        'scroll(500,500,"down",5)',
        'type("hello",enter=1,clear=0)',
        'key("Control+a")',
        'goto("https://example.com")',
        "back()",
        'app("Notes")',
        "wait(1.5)",
        'done("ok")',
        'fail("blocked")',
    ):
        assert re.fullmatch(COMPACT_ACTION_REGEX, valid_call), f"COMPACT_ACTION_REGEX rejected {valid_call!r}"
    sc_down = parse_compact_action('scroll(500,500,"down",5)', 1280, 720, 13, regions=[reg1])
    assert sc_down is not None and sc_down.action == "scroll" and sc_down.scroll_dy == -500 and sc_down.scroll_dx == 0
    sc_up = parse_compact_action('scroll(@1:500,500,"up",3)', 1280, 720, 14, regions=[reg1])
    assert sc_up is not None and sc_up.action == "scroll" and sc_up.scroll_dy == 300 and sc_up.x == 1056
    sc_right = parse_compact_action('scroll(500,500,"right",4)', 1280, 720, 15, regions=[reg1])
    assert sc_right is not None and sc_right.scroll_dx == 400 and sc_right.scroll_dy == 0
    ty_new = parse_compact_action('type("hello", enter=1, clear=1)', 1280, 720, 16)
    assert ty_new is not None and ty_new.submit is True and ty_new.replace is True
    wt_act = parse_compact_action("wait(1.5)", 1280, 720, 17)
    assert wt_act is not None and wt_act.action == "wait" and wt_act.wait_s == 1.5
    fl_act = parse_compact_action('fail("login captcha")', 1280, 720, 18)
    assert fl_act is not None and fl_act.done is True and fl_act.status == "failure" and fl_act.result == "login captcha"


def test_token_entropy_ignores_coordinate_digits_and_quoted_text() -> None:
    import math
    from pineapple.backend import token_entropy_stats

    hi = [{"logprob": math.log(0.45)}, {"logprob": math.log(0.45)}, {"logprob": math.log(0.10)}]
    lo = [{"logprob": math.log(0.99)}, {"logprob": math.log(0.01)}]
    # Confident click verb + noisy coordinate digits + noisy done summary text -> low semantic entropy
    items = [
        {"token": "click", "top_logprobs": lo},
        {"token": "(", "top_logprobs": hi},
        {"token": "4", "top_logprobs": hi},
        {"token": "9", "top_logprobs": hi},
        {"token": "8", "top_logprobs": hi},
        {"token": ",", "top_logprobs": hi},
        {"token": "5", "top_logprobs": hi},
        {"token": "0", "top_logprobs": hi},
        {"token": "2", "top_logprobs": hi},
        {"token": ")", "top_logprobs": hi},
        {"token": ";", "top_logprobs": hi},
        {"token": "done", "top_logprobs": lo},
        {"token": '("', "top_logprobs": hi},
        {"token": "Finished", "top_logprobs": hi},
        {"token": '")', "top_logprobs": hi},
    ]
    h_low, p_hi = token_entropy_stats(items)
    assert h_low < 0.15 and p_hi > 0.95

    # Uncertain verb choice (click vs scroll) -> high semantic entropy still triggers S2
    h_verb, _ = token_entropy_stats([{"token": "click", "top_logprobs": hi}, {"token": "(500,300)", "top_logprobs": lo}])
    assert h_verb > 0.90

    from pineapple.backend import split_think_and_content
    r_trunc, c_trunc = split_think_and_content("Looking at the screen, I should click...", prompt_opened_think=True)
    assert r_trunc.startswith("Looking at") and c_trunc == ""
    r_nonqwen, c_nonqwen = split_think_and_content("click(500,300)", prompt_opened_think=False)
    assert r_nonqwen == "" and c_nonqwen == "click(500,300)"
    r_ok, c_ok = split_think_and_content("<think>Plan</think>\nclick(500,300)", prompt_opened_think=True)
    assert r_ok == "Plan" and c_ok == "click(500,300)"
    # Prose mentioning a compact call mid-sentence must NOT be executed
    assert parse_compact_action('I should probably run type("hello") next.', 1280, 720, 19) is None
    # Clean final action line after brief lead-in line parses cleanly
    lead = parse_compact_action("Next step:\nclick(500,300); key(\"Enter\")", 1280, 720, 20)
    assert lead is not None and lead.action == "left_click" and len(lead.extra_actions) == 1


def test_action_repeat_escalates_only_when_stagnant_or_looping() -> None:
    sess = _VLLMSession(
        config=SessionConfig(width=1280, height=720, instruction="Open filter and click row"),
        sys_prompt="sys",
        step_count=3,
        repeat_streak=2,
        last_action_summary="left_click(374,651)",
    )

    # Action #2 opened a new popover or navigated to a new page (not stagnant, revisits=0) -> no false loop.
    eff_prog = effective_repeat_streak(sess, revisits=0, step_stagnant=False)
    assert eff_prog == 0
    assert (
        select_escalation_reason(
            sess=sess,
            revisits=0,
            step_changed=0.05,
            force_thinking=False,
            entropy_threshold=0.85,
            dual_model=False,
            rollover_due=False,
            repeat_streak=eff_prog,
        )
        == ""
    )
    prompt_prog = build_stateful_prompt_text(sess, "", revisits=0, compact=False, repeat_streak=eff_prog)
    assert "Action loop detected" not in prompt_prog

    # Stagnant screen -> true action_repeat escalation.
    eff_stuck = effective_repeat_streak(sess, revisits=0, step_stagnant=True)
    assert eff_stuck == 2
    assert (
        select_escalation_reason(
            sess=sess,
            revisits=0,
            step_changed=0.0,
            force_thinking=False,
            entropy_threshold=0.85,
            dual_model=False,
            rollover_due=False,
            repeat_streak=eff_stuck,
        )
        == "action_repeat:2"
    )
    prompt_stuck = build_stateful_prompt_text(sess, "", revisits=0, compact=False, repeat_streak=eff_stuck)
    assert "Action loop detected" in prompt_stuck

    # Toggle back to earlier state (revisits=1) even with visual diff -> still caught as loop.
    eff_toggle = effective_repeat_streak(sess, revisits=1, step_stagnant=False)
    assert eff_toggle == 2


def test_vllm_backend_compound_and_constant_prefix() -> None:
    seen: list[dict] = []

    class MockVLLM(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode())
            seen.append(body)
            if body.get("continue_final_message"):
                xml = (
                    "\nkey\n</parameter>\n<parameter=keys>\n[\"cmd\", \"l\"]\n</parameter>\n</function>\n</tool_call>\n"
                    "<tool_call>\n<function=computer_use>\n<parameter=action>\ntype\n</parameter>\n"
                    "<parameter=text>\nexample.com\n</parameter>\n<parameter=submit>\ntrue\n</parameter>\n</function>\n</tool_call>"
                )
                chunks = [{"choices": [{"delta": {"content": xml}}]}]
            else:
                chunks = [
                    {"choices": [{"delta": {"reasoning": "Open browser."}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c0",
                                            "function": {"name": "computer_use", "arguments": '{"action":"open_app","app":"Helium"}'},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), MockVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        b = VLLMBackend(base_url=f"http://127.0.0.1:{port}", model="nvidia/Qwen3.8-27B-NVFP4", reasoning_effort="low")
        rgb0 = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb1 = rgb0.copy()
        rgb1[:64, :64] = 220
        try:
            b.open_session("s0", SessionConfig(width=1280, height=832, instruction="test", os_hint="macos", action_format="tool"))
            r0 = await b.step("s0", rgb0, 0)
            r1 = await b.step("s0", rgb1, 1)
            assert r0.action == "open_app" and r0.app == "Helium"
            assert r1.action == "key" and r1.key == "cmd+l" and len(r1.extra_actions) == 1
            assert r1.extra_actions[0]["submit"] is True
            for payload in seen:
                assert payload["chat_template_kwargs"]["enable_thinking"] is True
                assert payload["chat_template_kwargs"]["reasoning_effort"] == "low"
        finally:
            await b.close()
            srv.shutdown()

    asyncio.run(run())


def test_server_mid_turn_preemption_leaves_atomic_history() -> None:
    req_count = 0

    class SlowThenFastVLLM(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            nonlocal req_count
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            req_count += 1
            cur = req_count
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if cur == 1:
                    for _ in range(15):
                        self.wfile.write(b'data: {"choices":[{"delta":{"reasoning":"slow "}}]}\n\n')
                        self.wfile.flush()
                        time.sleep(0.1)
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"\\nleft_click\\n</parameter>\\n<parameter=coordinate>\\n[500,500]\\n</parameter>\\n</function>\\n</tool_call>"}}]}\n\n'
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    vllm_port = _free_port()
    ws_port = _free_port()
    http_srv = ThreadingHTTPServer(("127.0.0.1", vllm_port), SlowThenFastVLLM)
    threading.Thread(target=http_srv.serve_forever, daemon=True).start()

    async def run() -> None:
        backend = VLLMBackend(base_url=f"http://127.0.0.1:{vllm_port}", model="nvidia/Qwen3.8-27B-NVFP4")
        srv = PineappleServer(backend)
        async with websockets.serve(srv.handle_client, "127.0.0.1", ws_port, max_size=16 * 1024 * 1024):
            async with websockets.connect(f"ws://127.0.0.1:{ws_port}") as ws:
                await ws.send(
                    pack_json_msg(
                        MSG_OPEN,
                        {"width": 128, "height": 128, "instruction": "test", "action_format": "tool", "os_hint": "browser"},
                    )
                )
                t, ready = unpack_msg(bytes(await ws.recv()))
                assert t == MSG_READY
                sid = ready["session_id"]

                f0 = np.zeros((128, 128, 3), dtype=np.uint8)
                f1 = np.full((128, 128, 3), 240, dtype=np.uint8)
                pkt0, _ = pack_frame(0, True, f0, [], np.zeros((0, 32, 32, 3), dtype=np.uint8), 1.0, tile_size=32)
                pkt1, _ = pack_frame(1, True, f1, [], np.zeros((0, 32, 32, 3), dtype=np.uint8), 1.0, tile_size=32)

                t0 = time.perf_counter()
                await ws.send(pkt0)
                await asyncio.sleep(0.2)
                await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                await ws.send(pkt1)
                mt, act = unpack_msg(bytes(await ws.recv()))
                assert mt == MSG_ACTION and act["frame_id"] == 1
                assert (time.perf_counter() - t0) < 1.0
                sess = backend._sessions[sid]
                assert [m["role"] for m in sess.messages] == ["system", "user", "assistant", "tool"]
                assert len(sess.state_tracker.history) == 1
        await backend.close()
        http_srv.shutdown()

    asyncio.run(run())


def test_server_worker_exception_closes_socket_fast() -> None:
    class _BoomBackend:
        def open_session(self, session_id: str, config: SessionConfig) -> None:
            pass

        async def step(self, session_id: str, canvas_rgb: np.ndarray, frame_id: int, force_thinking: bool = False, env_state: str = ""):
            raise RuntimeError("simulated backend 500")

        def close_session(self, session_id: str) -> None:
            pass

        async def close(self) -> None:
            pass

    async def run() -> None:
        ws_port = _free_port()
        srv = PineappleServer(_BoomBackend())
        async with websockets.serve(srv.handle_client, "127.0.0.1", ws_port, max_size=32 * 1024 * 1024):
            async with websockets.connect(f"ws://127.0.0.1:{ws_port}", max_size=32 * 1024 * 1024) as ws:
                await ws.send(pack_json_msg(MSG_OPEN, {"width": 128, "height": 128, "tile_size": 32, "instruction": "Click"}))
                mt, _ = unpack_msg(bytes(await ws.recv()))
                assert mt == MSG_READY
                f0 = np.zeros((128, 128, 3), dtype=np.uint8)
                pkt0, _ = pack_frame(0, True, f0, [], np.zeros((0, 32, 32, 3), dtype=np.uint8), 1.0, tile_size=32)
                await ws.send(pkt0)
                closed = False
                try:
                    await asyncio.wait_for(ws.recv(), timeout=2.0)
                except websockets.exceptions.ConnectionClosed as exc:
                    closed = exc.rcvd is not None and exc.rcvd.code == 1011
                assert closed

    asyncio.run(run())


def test_http_vllm_backend_compact_stateful_parity() -> None:
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            seen.append(json.loads(self.rfile.read(length)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            body = 'data: {"choices":[{"delta":{"content":"click(500,300); key(\\"Enter\\")"}}]}\n\ndata: [DONE]\n\n'
            self.wfile.write(body.encode("utf-8"))

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def run() -> None:
        be = VLLMBackend(base_url=f"http://127.0.0.1:{port}", model="nvidia/Qwen3.8-27B-NVFP4")
        be.open_session("c", SessionConfig(width=1280, height=720, instruction="Click", action_format="compact"))
        res = await be.step("c", np.zeros((128, 128, 3), dtype=np.uint8), 0)
        assert res.action == "left_click" and len(res.extra_actions) == 1
        req = seen[0]
        assert req["max_tokens"] == 96
        assert "structured_outputs" not in req
        assert req["chat_template_kwargs"]["enable_thinking"] is True
        assert req["messages"][-1] == {"role": "assistant", "content": "\n</think>\n"}
        await be.close()
        srv.shutdown()

    asyncio.run(run())
