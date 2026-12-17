import asyncio
from dataclasses import dataclass
import json
import socket
import time

import numpy as np
from PIL import Image
import websockets

from pineapple.backend import SessionConfig
from pineapple.engine import EngineConfig, InProcVLLMBackend, build_engine_kwargs, build_speculative_config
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


@dataclass
class _FakeLogprob:
    decoded_token: str
    logprob: float


@dataclass
class _FakeCompletion:
    text: str
    token_ids: list[int]
    logprobs: list[dict[int, _FakeLogprob]] | None = None


@dataclass
class _FakeRequestOutput:
    prompt_token_ids: list[int]
    outputs: list[_FakeCompletion]
    num_cached_tokens: int = 0


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        parts = [f"effort={kwargs.get('reasoning_effort')}|think={kwargs.get('enable_thinking')}"]
        for m in messages:
            role = m["role"]
            if role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    args = tc["function"]["arguments"]
                    assert isinstance(args, dict), f"InProc template requires dict arguments, got {type(args)}"
                parts.append(f"A:{json.dumps(m['tool_calls'], sort_keys=True)}")
            elif isinstance(m.get("content"), list):
                img_n = sum(1 for item in m["content"] if item.get("type") == "image")
                txt = "".join(item.get("text", "") for item in m["content"] if item.get("type") == "text")
                parts.append(f"{role}:IMGx{img_n}:{txt}")
            else:
                parts.append(f"{role}:{m.get('content', '')}")
        return "\n".join(parts)


class _FakeAsyncLLM:
    def __init__(self, slow_first: bool = False, prompt_tokens_per_img: int = 1200) -> None:
        self.slow_first = slow_first
        self.prompt_tokens_per_img = prompt_tokens_per_img
        self.seen_prompts: list[dict] = []
        self.aborted: list[str] = []
        self._call_n = 0

    async def abort(self, req_id: str) -> None:
        self.aborted.append(req_id)

    async def generate(self, prompt_input, sampling_params, request_id: str):
        self._call_n += 1
        call_idx = self._call_n
        self.seen_prompts.append(
            {
                "req_id": request_id,
                "prompt": prompt_input["prompt"],
                "images": list(prompt_input["multi_modal_data"]["image"]),
                "params": sampling_params,
            }
        )
        if self.slow_first and call_idx == 1:
            for _ in range(20):
                await asyncio.sleep(0.08)
                yield _FakeRequestOutput(
                    prompt_token_ids=[1] * 1000,
                    outputs=[_FakeCompletion(text="thinking...", token_ids=[1, 2])],
                    num_cached_tokens=0,
                )
        imgs = prompt_input["multi_modal_data"]["image"]
        ptoks = len(imgs) * self.prompt_tokens_per_img + 200
        cached = max(0, (len(imgs) - 1) * self.prompt_tokens_per_img)
        if "<parameter=action>" in prompt_input["prompt"].splitlines()[-1]:
            text = (
                "\nkey\n</parameter>\n<parameter=keys>\n[\"cmd\", \"l\"]\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=computer_use>\n<parameter=action>\ntype\n</parameter>\n"
                "<parameter=text>\nexample.com\n</parameter>\n<parameter=submit>\ntrue\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            text = (
                "Brief plan for current screen.\n</think>\n\n"
                "<tool_call>\n<function=computer_use>\n<parameter=action>\nopen_app\n</parameter>\n"
                "<parameter=app>\nHelium\n</parameter>\n</function>\n</tool_call>"
            )
        lps = [{1: _FakeLogprob("k", -0.05), 2: _FakeLogprob("x", -3.0)}]
        await asyncio.sleep(0.01)
        yield _FakeRequestOutput(
            prompt_token_ids=[1] * ptoks,
            outputs=[_FakeCompletion(text=text, token_ids=[1, 2, 3, 4], logprobs=lps)],
            num_cached_tokens=cached,
        )


def test_speculative_config_modes() -> None:
    d = build_speculative_config("dflash2", "incoai/Qwen3.8-27B-DFlash2")
    assert d == {"method": "dflash", "model": "incoai/Qwen3.8-27B-DFlash2", "num_speculative_tokens": 7}
    assert build_speculative_config("mtp", "x") == {"method": "mtp", "num_speculative_tokens": 5}
    assert build_speculative_config("none", "x") is None

    supported = {
        "model", "max_model_len", "kv_cache_dtype", "gpu_memory_utilization",
        "max_num_seqs", "max_num_batched_tokens", "enable_prefix_caching",
        "speculative_config", "prefix_match_unit", "enable_mamba_shared_prefix_checkpoint",
        "prefix_caching_hash_algo", "mm_tensor_ipc", "limit_mm_per_prompt",
        "use_replayssm", "replayssm_buffer_len", "compilation_config",
    }
    kw = build_engine_kwargs(
        EngineConfig(
            prefix_match_unit=64,
            enable_mamba_shared_prefix_checkpoint=True,
            cudagraph_mm_encoder=True,
            compile_mm_encoder=True,
            max_prefill_cudagraph_capture_tokens=2048,
            enable_qk_norm_rope_fusion=True,
            dflash_attention_backend="FLASH_ATTN",
            dflash_kv_cache_dtype="auto",
            use_replayssm=True,
            mm_tensor_ipc="torch_shm",
        ),
        supported,
    )
    assert kw["limit_mm_per_prompt"] == {"video": 0}
    assert kw["prefix_caching_hash_algo"] == "sha256"
    assert kw["mm_tensor_ipc"] == "torch_shm"
    assert kw["use_replayssm"] is True and kw["replayssm_buffer_len"] == 16
    assert kw["speculative_config"]["attention_backend"] == "FLASH_ATTN"
    assert kw["speculative_config"]["kv_cache_dtype"] == "auto"
    assert kw["compilation_config"]["cudagraph_mm_encoder"] is True
    assert kw["compilation_config"]["max_prefill_cudagraph_capture_tokens"] == 2048
    assert kw["compilation_config"]["pass_config"] == {"enable_qk_norm_rope_fusion": True}

    default_kw = build_engine_kwargs(EngineConfig(), supported)
    assert default_kw["compilation_config"]["cudagraph_mm_encoder"] is True
    assert default_kw["compilation_config"]["max_prefill_cudagraph_capture_tokens"] == 2048
    assert default_kw["speculative_config"]["attention_backend"] == "FLASH_ATTN"
    assert "mm_tensor_ipc" not in default_kw and "use_replayssm" not in default_kw


def test_inproc_zero_copy_compound_cached_tokens_and_rollover() -> None:
    tok = _FakeTokenizer()
    eng = _FakeAsyncLLM(prompt_tokens_per_img=1200)
    be = InProcVLLMBackend(
        config=EngineConfig(model="nvidia/Qwen3.8-27B-NVFP4", reasoning_effort="low"),
        engine=eng,
        tokenizer=tok,
    )

    async def run() -> None:
        cfg = SessionConfig(
            width=1280,
            height=832,
            instruction="Check GitHub",
            os_hint="macos",
            action_format="tool",
            rollover_token_limit=2600,
        )
        be.open_session("s1", cfg)
        f0 = np.zeros((64, 64, 3), dtype=np.uint8)
        f1 = np.full((64, 64, 3), 120, dtype=np.uint8)
        f2 = np.full((64, 64, 3), 240, dtype=np.uint8)

        r0 = await be.step("s1", f0, 0)
        assert r0.thinking_used is True and r0.action == "open_app" and r0.app == "Helium"
        assert r0.reasoning == "Brief plan for current screen."
        assert r0.prompt_tokens == 1400 and r0.cached_tokens == 0
        assert isinstance(eng.seen_prompts[0]["images"][0], Image.Image)

        r1 = await be.step("s1", f1, 1)
        assert r1.thinking_used is False and r1.action == "key" and r1.key == "cmd+l"
        assert len(r1.extra_actions) == 1 and r1.extra_actions[0]["submit"] is True
        assert r1.prompt_tokens == 2600 and r1.cached_tokens == 1200
        assert len(eng.seen_prompts[1]["images"]) == 2
        assert tok.calls[0]["kwargs"]["enable_thinking"] is True
        assert tok.calls[1]["kwargs"]["enable_thinking"] is True
        assert tok.calls[1]["kwargs"]["reasoning_effort"] == "low"

        r2 = await be.step("s1", f2, 2)
        assert r2.escalation_reason == "context_rollover" and r2.thinking_used is True
        assert len(eng.seen_prompts[2]["images"]) == 1
        assert be._sessions["s1"].rollover_count == 1
        assert "Context rolled over cleanly at step 2" in eng.seen_prompts[2]["prompt"]

    asyncio.run(run())


def test_inproc_concurrent_c8_and_server_abort() -> None:
    tok = _FakeTokenizer()
    eng = _FakeAsyncLLM()
    be = InProcVLLMBackend(config=EngineConfig(), engine=eng, tokenizer=tok)

    async def run_c8() -> None:
        cfg = SessionConfig(width=1280, height=720, instruction="click", os_hint="browser", action_format="tool")
        for i in range(8):
            be.open_session(f"sess_{i}", cfg)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        results = await asyncio.gather(*[be.step(f"sess_{i}", rgb, i) for i in range(8)])
        assert len(results) == 8 and all(r.action == "key" for r in results)
        assert len({p["req_id"] for p in eng.seen_prompts}) == 8

    asyncio.run(run_c8())

    tok2 = _FakeTokenizer()
    eng2 = _FakeAsyncLLM(slow_first=True)
    be2 = InProcVLLMBackend(config=EngineConfig(), engine=eng2, tokenizer=tok2)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def run_abort() -> None:
        srv = PineappleServer(be2)
        async with websockets.serve(srv.handle_client, "127.0.0.1", port, max_size=16 * 1024 * 1024):
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(pack_json_msg(MSG_OPEN, {"width": 64, "height": 64, "instruction": "test", "os_hint": "browser"}))
                t, ready = unpack_msg(bytes(await ws.recv()))
                assert t == MSG_READY
                sid = ready["session_id"]

                f0 = np.zeros((64, 64, 3), dtype=np.uint8)
                f1 = np.full((64, 64, 3), 240, dtype=np.uint8)
                pkt0, _ = pack_frame(0, True, f0, [], np.zeros((0, 32, 32, 3), dtype=np.uint8), 1.0, tile_size=32)
                pkt1, _ = pack_frame(1, True, f1, [], np.zeros((0, 32, 32, 3), dtype=np.uint8), 1.0, tile_size=32)

                t0 = time.perf_counter()
                await ws.send(pkt0)
                await asyncio.sleep(0.15)
                await ws.send(pack_json_msg(MSG_INTERRUPT, {}))
                await ws.send(pkt1)
                mt, act = unpack_msg(bytes(await ws.recv()))
                assert mt == MSG_ACTION and act["frame_id"] == 1
                assert (time.perf_counter() - t0) < 1.0
                assert len(eng2.aborted) == 1
                sess = be2._sessions[sid]
                assert len(sess.images) == 1 and len(sess.state_tracker.history) == 1

    asyncio.run(run_abort())


def test_inproc_multiregion_pframe_and_s2_keyframe_reset() -> None:
    tok = _FakeTokenizer()

    class _PFrameFakeLLM(_FakeAsyncLLM):
        async def generate(self, prompt_input, sampling_params, request_id, **kwargs):
            imgs = prompt_input["multi_modal_data"]["image"]
            self.seen_prompts.append(
                {
                    "req_id": request_id,
                    "prompt": prompt_input["prompt"],
                    "images": list(imgs),
                    "sizes": [im.size for im in imgs],
                }
            )
            step = len(self.seen_prompts) - 1
            if step == 1:
                text = "\nleft_click\n</parameter>\n<parameter=coordinate>\n[1, 500, 500]\n</parameter>\n</function>\n</tool_call>"
            elif step == 2:
                text = (
                    "<think>Check full frame.</think>\n"
                    "<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
                    "<parameter=coordinate>\n[500, 500]\n</parameter>\n</function>\n</tool_call>"
                )
            else:
                text = "\nwait\n</parameter>\n</function>\n</tool_call>"
            yield _FakeRequestOutput(
                outputs=[_FakeCompletion(text=text, token_ids=[1, 2, 3], logprobs=[])],
                prompt_token_ids=list(range(1000)),
                num_cached_tokens=800 if step > 0 else 0,
            )

    eng = _PFrameFakeLLM()
    be = InProcVLLMBackend(
        config=EngineConfig(pframe_mode="multiregion", pframe_max_area_ratio=0.35, pframe_max_gop=7, pframe_min_crop_px=64),
        engine=eng,
        tokenizer=tok,
    )

    async def run() -> None:
        cfg = SessionConfig(width=1280, height=720, instruction="Click button", os_hint="browser", action_format="tool")
        be.open_session("mr", cfg)
        f0 = np.full((720, 1280, 3), 240, dtype=np.uint8)
        f1 = f0.copy()
        # Dirty box at x=[960..1088], y=[128..192] -> with halo=1 (32px), crop is x=[928..1120], y=[96..224] (center 1024, 160)
        f1[128:192, 960:1088] = (220, 40, 40)

        r0 = await be.step("mr", f0, 0)
        assert r0.action == "wait" and eng.seen_prompts[0]["sizes"] == [(960, 544)]
        assert be._sessions["mr"].pframe_streak == 0

        r1 = await be.step("mr", f1, 1)
        assert r1.action == "left_click"
        # Step 1 sent a small crop instead of full 1280x720!
        assert eng.seen_prompts[1]["sizes"][1] != (1280, 720)
        assert eng.seen_prompts[1]["sizes"][1][0] <= 256 and eng.seen_prompts[1]["sizes"][1][1] <= 192
        assert abs(r1.x - 1024) <= 2 and abs(r1.y - 160) <= 2
        assert be._sessions["mr"].pframe_streak == 1

        # Step 2 forces S2 thinking -> must auto-reset to full 1280x720 I-frame and reset pframe_streak=0!
        f2 = f1.copy()
        f2[200:260, 960:1088] = (30, 120, 220)
        r2 = await be.step("mr", f2, 2, force_thinking=True)
        assert r2.thinking_used is True
        assert eng.seen_prompts[2]["sizes"][-1] == (1280, 720)
        assert be._sessions["mr"].pframe_streak == 0

    asyncio.run(run())


def test_inproc_uses_renderer_render_cmpl_async() -> None:
    tok = _FakeTokenizer()
    rendered_inputs: list[dict] = []

    class _FakeRenderer:
        async def render_cmpl_async(self, prompts):
            rendered_inputs.append(prompts[0])
            return [{"type": "multimodal", "rendered": True, **prompts[0]}]

    class _RendererEngine(_FakeAsyncLLM):
        def __init__(self) -> None:
            super().__init__()
            self.renderer = _FakeRenderer()
            self.received: list[dict] = []

        async def generate(self, prompt_input, sampling_params, request_id, **kwargs):
            self.received.append(prompt_input)
            yield _FakeRequestOutput(
                outputs=[_FakeCompletion(text="click(500,300)", token_ids=[1, 2], logprobs=[])],
                prompt_token_ids=list(range(900)),
                num_cached_tokens=0,
            )

    eng = _RendererEngine()
    be = InProcVLLMBackend(config=EngineConfig(model="nvidia/Qwen3.8-27B-NVFP4"), engine=eng, tokenizer=tok)

    async def run() -> None:
        be.open_session("r1", SessionConfig(width=1280, height=720, instruction="Click button", action_format="compact"))
        res = await be.step("r1", np.zeros((720, 1280, 3), dtype=np.uint8), 0)
        assert res.action == "left_click" and res.x == 640 and res.y == 216
        assert len(rendered_inputs) == 1
        assert eng.received[0].get("type") == "multimodal" and eng.received[0].get("rendered") is True
        assert "multi_modal_uuids" in eng.received[0]

    asyncio.run(run())


def test_inproc_budget_forcing_closes_truncated_think() -> None:
    class _OpenThinkTokenizer(_FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs) -> str:
            return super().apply_chat_template(messages, **kwargs) + "\n<think>"

    class _TruncatedThinkLLM(_FakeAsyncLLM):
        async def generate(self, prompt_input, sampling_params, request_id, **kwargs):
            self.seen_prompts.append({"req_id": request_id, "prompt": prompt_input["prompt"]})
            if len(self.seen_prompts) == 1:
                text = "Looking at the screen, I see the submit button at (500, 300)..."
            else:
                text = "click(500,300)"
            yield _FakeRequestOutput(
                outputs=[_FakeCompletion(text=text, token_ids=[1, 2, 3], logprobs=[])],
                prompt_token_ids=list(range(900)),
                num_cached_tokens=850 if len(self.seen_prompts) > 1 else 0,
            )

    eng = _TruncatedThinkLLM()
    be = InProcVLLMBackend(
        config=EngineConfig(model="nvidia/Qwen3.8-27B-NVFP4"),
        engine=eng,
        tokenizer=_OpenThinkTokenizer(),
    )

    async def run() -> None:
        be.open_session("bf", SessionConfig(width=1280, height=720, instruction="Click submit", action_format="compact"))
        res = await be.step("bf", np.zeros((720, 1280, 3), dtype=np.uint8), 0, force_thinking=True)
        assert res.action == "left_click" and res.x == 640 and res.y == 216
        assert len(eng.seen_prompts) == 2
        assert eng.seen_prompts[1]["prompt"].endswith("\n</think>\n")
        assert res.reasoning.startswith("Looking at the screen")

    asyncio.run(run())


def test_inproc_cancel_during_budget_forcing_preserves_state_tracker() -> None:
    class _OpenThinkTokenizer(_FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs) -> str:
            return super().apply_chat_template(messages, **kwargs) + "\n<think>"

    class _SlowContinuationLLM(_FakeAsyncLLM):
        async def generate(self, prompt_input, sampling_params, request_id, **kwargs):
            self.seen_prompts.append({"req_id": request_id})
            if len(self.seen_prompts) == 1:
                yield _FakeRequestOutput(
                    outputs=[_FakeCompletion(text="Unfinished thinking...", token_ids=[1, 2], logprobs=[])],
                    prompt_token_ids=list(range(900)),
                )
            else:
                await asyncio.sleep(5.0)
                yield _FakeRequestOutput(outputs=[_FakeCompletion(text="click(500,300)", token_ids=[1], logprobs=[])], prompt_token_ids=[1])

    eng = _SlowContinuationLLM()
    be = InProcVLLMBackend(
        config=EngineConfig(model="nvidia/Qwen3.8-27B-NVFP4"),
        engine=eng,
        tokenizer=_OpenThinkTokenizer(),
    )

    async def run() -> None:
        be.open_session("bfc", SessionConfig(width=1280, height=720, instruction="Click", action_format="compact"))
        task = asyncio.create_task(be.step("bfc", np.zeros((720, 1280, 3), dtype=np.uint8), 0, force_thinking=True))
        await asyncio.sleep(0.05)
        task.cancel()
        cancelled = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
        assert cancelled
        assert len(be._sessions["bfc"].state_tracker.history) == 0
        assert len(eng.aborted) == 1

    asyncio.run(run())


def test_inproc_rollover_clamps_below_max_model_len() -> None:
    tok = _FakeTokenizer()
    eng = _FakeAsyncLLM(prompt_tokens_per_img=14_000)
    be = InProcVLLMBackend(
        config=EngineConfig(model="nvidia/Qwen3.8-27B-NVFP4", max_model_len=32768),
        engine=eng,
        tokenizer=tok,
    )

    async def run() -> None:
        be.open_session("cap", SessionConfig(width=1280, height=720, instruction="Play", action_format="tool"))
        await be.step("cap", np.zeros((720, 1280, 3), dtype=np.uint8), 0)
        await be.step("cap", np.full((720, 1280, 3), 120, dtype=np.uint8), 1)
        await be.step("cap", np.full((720, 1280, 3), 240, dtype=np.uint8), 2)
        assert be._sessions["cap"].rollover_count == 1

    asyncio.run(run())

