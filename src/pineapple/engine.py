from __future__ import annotations

import asyncio
from dataclasses import dataclass, fields
import inspect
import os
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image

from pineapple.backend import (
    COMPACT_ACTION_REGEX,
    XML_TOOL_PREFILL,
    ActionResult,
    SessionConfig,
    _VLLMSession,
    build_computer_use_tool,
    build_rollover_summary,
    build_stateful_prompt_text,
    build_system_prompt,
    commit_and_build_action,
    effective_repeat_streak,
    select_escalation_reason,
    split_think_and_content,
    token_entropy_stats,
)


from pineapple.pframe import RegionBox, build_pframe_regions, should_send_pframe

DEFAULT_DFLASH_MODEL = "incoai/Qwen3.8-27B-DFlash2"


@dataclass(frozen=True)
class EngineConfig:
    model: str = "nvidia/Qwen3.8-27B-NVFP4"
    max_model_len: int = 65536
    kv_cache_dtype: str = "fp8"
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 8192
    spec_mode: str = "dflash2"
    dflash_model: str = DEFAULT_DFLASH_MODEL
    mtp_num_spec_tokens: int = 5
    engram_config: dict[str, Any] | None = None
    trust_remote_code: bool = False
    prefix_match_unit: int | None = None
    enable_mamba_shared_prefix_checkpoint: bool = False
    reasoning_effort: str = "low"
    s1_entropy_threshold: float = 0.85
    pframe_mode: str = "off"
    pframe_max_area_ratio: float = 0.45
    pframe_max_gop: int = 7
    pframe_min_crop_px: int = 448
    pframe_upscale: float = 1.0
    pframe_include_bounds: bool = False
    s1_image_width: int | None = 960
    s1_image_height: int | None = 544
    use_stateless_regex: bool = True
    lora_path: str = ""
    max_lora_rank: int = 32
    use_mm_uuids: bool = True
    disable_video_modality: bool = True
    prefix_caching_hash_algo: str = "sha256"
    mm_tensor_ipc: str | None = None
    cudagraph_mm_encoder: bool = True
    encoder_cudagraph_token_budgets: tuple[int, ...] = (64, 128, 256, 512, 1024)
    encoder_cudagraph_max_vision_items_per_batch: int = 8
    compile_mm_encoder: bool = False
    max_prefill_cudagraph_capture_tokens: int | None = 2048
    enable_qk_norm_rope_fusion: bool = True
    dflash_attention_backend: str | None = "FLASH_ATTN"
    dflash_kv_cache_dtype: str | None = "auto"
    use_replayssm: bool = False
    replayssm_buffer_len: int = 16


def build_speculative_config(
    spec_mode: str,
    dflash_model: str,
    *,
    dflash_attention_backend: str | None = None,
    dflash_kv_cache_dtype: str | None = None,
    mtp_num_spec_tokens: int = 5,
) -> dict[str, Any] | None:
    mode = spec_mode.strip().lower()
    if mode == "dflash2":
        cfg: dict[str, Any] = {"method": "dflash", "model": dflash_model, "num_speculative_tokens": 7}
        if dflash_attention_backend:
            cfg["attention_backend"] = dflash_attention_backend
        if dflash_kv_cache_dtype:
            cfg["kv_cache_dtype"] = dflash_kv_cache_dtype
        return cfg
    if mode == "mtp":
        return {"method": "mtp", "num_speculative_tokens": int(mtp_num_spec_tokens)}
    if mode in ("none", "off", ""):
        return None
    raise ValueError(f"Unknown spec_mode: {spec_mode!r}")


def build_engine_kwargs(config: EngineConfig, supported: set[str]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": config.model,
        "max_model_len": config.max_model_len,
        "kv_cache_dtype": config.kv_cache_dtype,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "max_num_seqs": config.max_num_seqs,
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "enable_prefix_caching": True,
    }
    spec_cfg = build_speculative_config(
        config.spec_mode,
        config.dflash_model,
        dflash_attention_backend=config.dflash_attention_backend,
        dflash_kv_cache_dtype=config.dflash_kv_cache_dtype,
        mtp_num_spec_tokens=config.mtp_num_spec_tokens,
    )
    if spec_cfg is not None:
        kwargs["speculative_config"] = spec_cfg
    if config.engram_config is not None and "engram_config" in supported:
        kwargs["engram_config"] = dict(config.engram_config)
    if config.trust_remote_code and "trust_remote_code" in supported:
        kwargs["trust_remote_code"] = True
    if config.prefix_match_unit is not None and "prefix_match_unit" in supported:
        kwargs["prefix_match_unit"] = config.prefix_match_unit
    if config.enable_mamba_shared_prefix_checkpoint and "enable_mamba_shared_prefix_checkpoint" in supported:
        kwargs["enable_mamba_shared_prefix_checkpoint"] = True
    if config.prefix_caching_hash_algo and "prefix_caching_hash_algo" in supported:
        kwargs["prefix_caching_hash_algo"] = config.prefix_caching_hash_algo
    if config.mm_tensor_ipc and "mm_tensor_ipc" in supported:
        kwargs["mm_tensor_ipc"] = config.mm_tensor_ipc
    if config.disable_video_modality and "limit_mm_per_prompt" in supported:
        kwargs["limit_mm_per_prompt"] = {"video": 0}
    if config.use_replayssm and "use_replayssm" in supported:
        kwargs["use_replayssm"] = True
        if "replayssm_buffer_len" in supported:
            kwargs["replayssm_buffer_len"] = config.replayssm_buffer_len

    comp_cfg: dict[str, Any] = {}
    if config.cudagraph_mm_encoder:
        comp_cfg["cudagraph_mm_encoder"] = True
        if config.encoder_cudagraph_token_budgets:
            comp_cfg["encoder_cudagraph_token_budgets"] = list(config.encoder_cudagraph_token_budgets)
        comp_cfg["encoder_cudagraph_max_vision_items_per_batch"] = config.encoder_cudagraph_max_vision_items_per_batch
    if config.compile_mm_encoder:
        comp_cfg["compile_mm_encoder"] = True
    if config.max_prefill_cudagraph_capture_tokens is not None:
        comp_cfg["max_prefill_cudagraph_capture_tokens"] = config.max_prefill_cudagraph_capture_tokens
    if config.enable_qk_norm_rope_fusion:
        comp_cfg["pass_config"] = {"enable_qk_norm_rope_fusion": True}
    if comp_cfg and "compilation_config" in supported:
        kwargs["compilation_config"] = comp_cfg

    if config.lora_path and "enable_lora" in supported:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = config.max_lora_rank
        kwargs["max_loras"] = 2
    return kwargs


def _extract_vllm_logprobs(vllm_logprobs: Any) -> list[dict[str, Any]]:
    if not vllm_logprobs:
        return []
    items: list[dict[str, Any]] = []
    for pos_map in vllm_logprobs:
        if not isinstance(pos_map, dict) or not pos_map:
            continue
        entries = list(pos_map.values())
        top_entries = sorted(entries, key=lambda e: float(getattr(e, "logprob", -1e9)), reverse=True)
        chosen = top_entries[0]
        tok_str = str(getattr(chosen, "decoded_token", "") or "")
        items.append(
            {
                "token": tok_str,
                "top_logprobs": [{"logprob": float(getattr(e, "logprob", -1e9))} for e in top_entries],
            }
        )
    return items


@dataclass
class _StubSamplingParams:
    max_tokens: int
    temperature: float
    presence_penalty: float = 0.0
    logprobs: int | None = None
    stop: list[str] | None = None
    structured_regex: str | None = None


class InProcVLLMBackend:
    """Embedded vLLM V1 AsyncLLM backend with zero-copy RGB ingestion and lock-free concurrency."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        engine: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.model = self.config.model
        self.reasoning_effort = self.config.reasoning_effort
        self.s1_entropy_threshold = self.config.s1_entropy_threshold
        self._sessions: dict[str, _VLLMSession] = {}
        self._engine = engine
        self._tokenizer = tokenizer
        self._sampling_cls: Any = None
        self._structured_cls: Any = None
        self._lora_request: Any = None
        if self._engine is None:
            self._init_vllm_engine()

    def _init_vllm_engine(self) -> None:
        if self.config.mm_tensor_ipc == "torch_shm":
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM

        try:
            from vllm.sampling_params import StructuredOutputsParams
        except ImportError:
            StructuredOutputsParams = None

        self._sampling_cls = SamplingParams
        self._structured_cls = StructuredOutputsParams

        supported = {f.name for f in fields(AsyncEngineArgs)}
        kwargs = build_engine_kwargs(self.config, supported)
        if self.config.lora_path and "enable_lora" in supported:
            from vllm.lora.request import LoRARequest

            self._lora_request = LoRARequest("pineapple_adapter", 1, self.config.lora_path)

        engine_args = AsyncEngineArgs(**kwargs)
        self._engine = AsyncLLM.from_engine_args(engine_args)
        if self._tokenizer is None:
            self._tokenizer = self._resolve_tokenizer()

    def _resolve_tokenizer(self) -> Any:
        if hasattr(self._engine, "get_tokenizer"):
            tok = self._engine.get_tokenizer()
            if not inspect.isawaitable(tok):
                return tok
        if hasattr(self._engine, "tokenizer") and self._engine.tokenizer is not None:
            return self._engine.tokenizer
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.config.model)

    def _ensure_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = self._resolve_tokenizer()
        return self._tokenizer

    def _resize_for_tier(self, img: Image.Image, *, use_thinking: bool) -> Image.Image:
        if use_thinking:
            return img
        tw = self.config.s1_image_width
        th = self.config.s1_image_height
        if not tw or not th or tw <= 0 or th <= 0:
            return img
        if img.width <= tw and img.height <= th:
            return img
        return img.resize((tw, th), Image.Resampling.BILINEAR)

    async def _prepare_engine_input(self, prompt_input: dict[str, Any]) -> Any:
        renderer = getattr(self._engine, "renderer", None)
        if renderer is None:
            return prompt_input
        if hasattr(renderer, "render_cmpl_async"):
            (engine_input,) = await renderer.render_cmpl_async([prompt_input])
            return engine_input
        if hasattr(renderer, "render_cmpl"):
            (engine_input,) = renderer.render_cmpl([prompt_input])
            return engine_input
        return prompt_input

    async def _generate_once(
        self,
        prompt_str: str,
        request_images: list[Image.Image],
        request_uuids: list[str],
        sampling_params: Any,
        req_id: str,
    ) -> tuple[Any, float | None]:
        prompt_input: dict[str, Any] = {
            "prompt": prompt_str,
            "multi_modal_data": {"image": request_images},
        }
        if self.config.use_mm_uuids and request_uuids:
            prompt_input["multi_modal_uuids"] = {"image": request_uuids}
        gen_kwargs: dict[str, Any] = {"request_id": req_id}
        if self._lora_request is not None:
            gen_kwargs["lora_request"] = self._lora_request
        first_tok_at: float | None = None
        final_out: Any = None
        try:
            engine_input = await self._prepare_engine_input(prompt_input)
            async for out in self._engine.generate(engine_input, sampling_params, **gen_kwargs):
                final_out = out
                outs = getattr(out, "outputs", None)
                if outs and (getattr(outs[0], "text", "") or getattr(outs[0], "token_ids", None)):
                    if first_tok_at is None:
                        first_tok_at = time.perf_counter()
        except asyncio.CancelledError:
            if hasattr(self._engine, "abort"):
                ab = self._engine.abort(req_id)
                if inspect.isawaitable(ab):
                    await ab
            raise
        return final_out, first_tok_at

    def _make_sampling_params(
        self,
        max_tokens: int,
        temperature: float,
        presence_penalty: float,
        want_logprobs: bool,
        stop: list[str] | None,
        regex: str | None,
        include_stop_str_in_output: bool = False,
    ) -> Any:
        if self._sampling_cls is None:
            return _StubSamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                presence_penalty=presence_penalty,
                logprobs=(5 if want_logprobs else None),
                stop=stop,
                structured_regex=regex,
            )
        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "presence_penalty": presence_penalty,
        }
        if want_logprobs:
            kwargs["logprobs"] = 5
        if stop:
            kwargs["stop"] = stop
            if include_stop_str_in_output:
                kwargs["include_stop_str_in_output"] = True
        if regex and self._structured_cls is not None:
            kwargs["structured_outputs"] = self._structured_cls(regex=regex)
        return self._sampling_cls(**kwargs)

    def open_session(self, session_id: str, config: SessionConfig) -> None:
        sys_prompt = build_system_prompt(config.action_format, config.os_hint, pframe_mode=self.config.pframe_mode)
        self._sessions[session_id] = _VLLMSession(
            config=config,
            sys_prompt=sys_prompt,
            messages=[{"role": "system", "content": sys_prompt}],
        )

    def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def close(self) -> None:
        if self._engine is not None and hasattr(self._engine, "shutdown"):
            res = self._engine.shutdown()
            if inspect.isawaitable(res):
                await res

    def _render_prompt(
        self,
        payload_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        compact: bool,
        use_thinking: bool,
        use_xml_jump: bool,
    ) -> str:
        tok = self._ensure_tokenizer()
        is_qwen = "qwen" in self.model.lower()
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": (not use_xml_jump),
            "continue_final_message": use_xml_jump,
        }
        if tools:
            tpl_kwargs["tools"] = tools
        if is_qwen:
            tpl_kwargs["enable_thinking"] = True
            tpl_kwargs["preserve_thinking"] = True
            if self.reasoning_effort:
                tpl_kwargs["reasoning_effort"] = self.reasoning_effort
        rendered = str(tok.apply_chat_template(payload_messages, **tpl_kwargs))
        if is_qwen and compact and not use_thinking:
            # Constant prefix with S2: close the empty <think> block cleanly without flipping enable_thinking
            if not rendered.rstrip().endswith("</think>"):
                rendered = f"{rendered}\n</think>\n"
        return rendered

    async def step(
        self,
        session_id: str,
        canvas_rgb: np.ndarray,
        frame_id: int,
        force_thinking: bool = False,
        env_state: str = "",
    ) -> ActionResult:
        t_start = time.perf_counter()
        sess = self._sessions[session_id]
        cfg = sess.config
        compact = cfg.action_format == "compact"
        revisits, step_changed, obs_grid = sess.state_tracker.peek(canvas_rgb, env_state=env_state)
        step_stagnant = sess.state_tracker.is_stagnant(obs_grid)
        eff_repeat = effective_repeat_streak(sess, revisits, step_stagnant)

        effective_rollover_limit = (
            min(cfg.rollover_token_limit, max(2048, int(self.config.max_model_len * 0.80)))
            if cfg.rollover_token_limit > 0
            else 0
        )
        rollover_due = (
            not cfg.stateless_single_frame
            and effective_rollover_limit > 0
            and sess.last_prompt_tokens >= effective_rollover_limit
        )
        escalation_reason = select_escalation_reason(
            sess=sess,
            revisits=revisits,
            step_changed=step_changed,
            force_thinking=force_thinking,
            entropy_threshold=self.s1_entropy_threshold,
            dual_model=False,
            rollover_due=rollover_due,
            repeat_streak=eff_repeat,
        )
        use_thinking = cfg.thinking or bool(escalation_reason)
        is_qwen = "qwen" in self.model.lower()
        use_xml_jump = is_qwen and (not compact) and (not use_thinking)

        env_prefix = f"[{env_state.strip()}]\n" if env_state.strip() else ""
        pending_user_msg: dict[str, Any] | None = None
        active_regions: list[RegionBox] = []
        sent_pframe = False
        step_images: list[Image.Image] = []

        if cfg.stateless_single_frame:
            pil_img = self._resize_for_tier(Image.fromarray(canvas_rgb), use_thinking=use_thinking)
            step_images = [pil_img]
            user_suffix = "Emit one compact action." if compact else "Emit one computer_use call."
            prompt_text = f"{env_prefix}Task: {cfg.instruction}\n{user_suffix}"
            request_messages: list[dict[str, Any]] = [
                {"role": "system", "content": sess.sys_prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]},
            ]
            request_images = [pil_img]
        else:
            rollover_summary = build_rollover_summary(sess) if rollover_due else ""
            prompt_text = build_stateful_prompt_text(
                sess,
                env_prefix,
                revisits,
                compact,
                rollover_summary,
                repeat_streak=eff_repeat,
            )
            if self.config.pframe_mode == "multiregion" and not rollover_due:
                regions, area_ratio = build_pframe_regions(
                    sess.last_rgb,
                    canvas_rgb,
                    min_crop_px=self.config.pframe_min_crop_px,
                )
                if should_send_pframe(
                    step_count=sess.step_count,
                    use_thinking=use_thinking,
                    regions=regions,
                    area_ratio=area_ratio,
                    pframe_streak=sess.pframe_streak,
                    max_area_ratio=self.config.pframe_max_area_ratio,
                    max_gop=self.config.pframe_max_gop,
                ):
                    sent_pframe = True
                    active_regions = regions
                    step_images = [r.crop_from(canvas_rgb, upscale=self.config.pframe_upscale) for r in regions]
                    user_content: list[dict[str, Any]] = []
                    for r in regions:
                        user_content.append({"type": "text", "text": r.tag(include_bounds=self.config.pframe_include_bounds)})
                        user_content.append({"type": "image"})
                    pframe_cue = (
                        "Changed crop(s) above; prefix @r: inside Region @r (e.g. click(@1:500,300)) "
                        "or @0: on the full screen (e.g. click(@0:966,36)). "
                        if compact
                        else ""
                    )
                    user_content.append({"type": "text", "text": f"{pframe_cue}{prompt_text}"})
                    pending_user_msg = {"role": "user", "content": user_content}

            if pending_user_msg is None:
                pil_img = self._resize_for_tier(Image.fromarray(canvas_rgb), use_thinking=use_thinking)
                step_images = [pil_img]
                pending_user_msg = {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
                }
            base_history = [{"role": "system", "content": sess.sys_prompt}] if rollover_due else sess.messages
            base_images = [] if rollover_due else sess.images
            base_uuids = [] if rollover_due else sess.image_uuids
            step_uuids = [f"{session_id}_{frame_id}_{i}_{uuid.uuid4().hex[:6]}" for i in range(len(step_images))]
            request_messages = [*base_history, pending_user_msg]
            request_images = [*base_images, *step_images]
            request_uuids = [*base_uuids, *step_uuids]

        if cfg.stateless_single_frame:
            step_uuids = [f"{session_id}_{frame_id}_{uuid.uuid4().hex[:6]}"]
            request_uuids = step_uuids

        payload_messages = (
            [*request_messages, {"role": "assistant", "content": XML_TOOL_PREFILL}]
            if use_xml_jump
            else request_messages
        )
        tools = None if compact else [build_computer_use_tool(cfg.os_hint)]
        prompt_str = self._render_prompt(payload_messages, tools, compact, use_thinking, use_xml_jump)

        stuck_level = max(revisits, eff_repeat)
        max_tokens = cfg.max_tokens_think if use_thinking else (96 if compact else cfg.max_tokens_act)
        include_stop = False
        if use_xml_jump and cfg.stateless_single_frame:
            stop: list[str] | None = ["</function>"]
        elif compact and cfg.stateless_single_frame and not use_thinking:
            stop = [")", "\n"]
            include_stop = True
        elif compact and not use_thinking:
            stop = ["\n"]
        else:
            stop = None
        regex = (
            COMPACT_ACTION_REGEX
            if (self.config.use_stateless_regex and compact and cfg.stateless_single_frame and not use_thinking)
            else None
        )
        sampling_params = self._make_sampling_params(
            max_tokens=max_tokens,
            temperature=(0.4 if stuck_level >= 2 else 0.0),
            presence_penalty=(0.4 if stuck_level >= 2 else 0.0),
            want_logprobs=(not cfg.stateless_single_frame),
            stop=stop,
            regex=regex,
            include_stop_str_in_output=include_stop,
        )

        req_id = f"{session_id}_{frame_id}_{uuid.uuid4().hex[:8]}"
        req_t0 = time.perf_counter()
        final_out, first_tok_at = await self._generate_once(
            prompt_str, request_images, request_uuids, sampling_params, req_id
        )

        prompt_tokens = len(getattr(final_out, "prompt_token_ids", None) or [])
        cached_tokens = int(getattr(final_out, "num_cached_tokens", 0) or 0)
        comp = final_out.outputs[0] if (final_out is not None and getattr(final_out, "outputs", None)) else None
        raw_text = str(getattr(comp, "text", "") or "")
        completion_tokens = len(getattr(comp, "token_ids", None) or [])
        logprob_items = _extract_vllm_logprobs(getattr(comp, "logprobs", None))
        action_entropy, min_top1_prob = token_entropy_stats(logprob_items)

        prompt_opened_think = prompt_str.rstrip().endswith("<think>")
        if use_xml_jump:
            reasoning, content = "", raw_text.strip()
        elif prompt_opened_think and "</think>" not in raw_text:
            reasoning = raw_text.strip()
            cont_params = self._make_sampling_params(
                max_tokens=(96 if compact else cfg.max_tokens_act),
                temperature=0.0,
                presence_penalty=0.0,
                want_logprobs=False,
                stop=(["\n"] if compact else None),
                regex=None,
            )
            cont_req_id = f"{session_id}_{frame_id}_bf_{uuid.uuid4().hex[:6]}"
            cont_out, _ = await self._generate_once(
                f"{prompt_str}{raw_text}\n</think>\n",
                request_images,
                request_uuids,
                cont_params,
                cont_req_id,
            )
            cont_comp = cont_out.outputs[0] if (cont_out is not None and getattr(cont_out, "outputs", None)) else None
            content = str(getattr(cont_comp, "text", "") or "").strip()
            completion_tokens += len(getattr(cont_comp, "token_ids", None) or [])
        else:
            reasoning, content = split_think_and_content(raw_text, prompt_opened_think=prompt_opened_think)

        t_end = time.perf_counter()
        sess.state_tracker.commit(obs_grid, step_changed)
        sess.last_entropy = 0.0 if use_thinking else action_entropy
        if not cfg.stateless_single_frame:
            sess.pending_error = ""

        ttft_ms = ((first_tok_at - req_t0) * 1000.0) if first_tok_at is not None else ((t_end - req_t0) * 1000.0)
        decode_ms = max(0.0, (t_end - req_t0) * 1000.0 - ttft_ms)
        server_ms = (t_end - t_start) * 1000.0

        telemetry: dict[str, Any] = {
            "server_ms": server_ms,
            "ttft_ms": ttft_ms,
            "decode_ms": decode_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "thinking_used": use_thinking,
            "escalation_reason": escalation_reason,
            "revisit_count": revisits,
            "action_entropy": action_entropy,
            "min_top1_prob": min_top1_prob,
            "prompt_text": prompt_text,
            "reasoning": reasoning,
            "model_used": self.model,
        }
        res = commit_and_build_action(
            sess=sess,
            frame_id=frame_id,
            compact=compact,
            use_xml_jump=use_xml_jump,
            use_thinking=use_thinking,
            rollover_due=rollover_due,
            env_prefix=env_prefix,
            pending_user_msg=pending_user_msg,
            pending_images=(None if cfg.stateless_single_frame else step_images),
            pending_image_uuids=(None if cfg.stateless_single_frame else step_uuids),
            active_regions=active_regions,
            content=content,
            reasoning=reasoning,
            tool_accum={},
            telemetry=telemetry,
            dict_tool_args=True,
        )
        if not cfg.stateless_single_frame and not res.raw_error:
            sess.last_rgb = canvas_rgb.copy()
            sess.pframe_streak = (sess.pframe_streak + 1) if sent_pframe else 0
        return res
