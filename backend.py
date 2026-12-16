from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
import json
import math
import re
import time
from typing import Any, Protocol

import httpx
import numpy as np
from PIL import Image

from protocol import VisualStateTracker


def build_computer_use_tool(os_hint: str) -> dict[str, Any]:
    actions = [
        "left_click",
        "double_click",
        "right_click",
        "hover",
        "drag",
        "type",
        "key",
        "scroll",
        "wait",
        "terminate",
    ]
    props: dict[str, Any] = {
        "action": {"type": "string", "enum": actions},
        "coordinate": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "end_coordinate": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "text": {"type": "string"},
        "replace": {"type": "boolean"},
        "submit": {"type": "boolean", "description": "If true on type, press Enter immediately after typing."},
        "keys": {"type": "array", "items": {"type": "string"}},
        "pixels": {"type": "number", "description": "Scroll delta: negative scrolls down, positive scrolls up."},
        "status": {"type": "string", "enum": ["success", "failure"]},
    }
    if os_hint == "macos":
        actions.insert(-2, "open_app")
        props["app"] = {"type": "string", "description": "macOS app name to focus or launch directly (e.g. Helium, Notes, Spotify)."}
    return {
        "type": "function",
        "function": {
            "name": "computer_use",
            "description": "Control the screen with mouse and keyboard on a 0..1000 normalized coordinate grid.",
            "parameters": {"type": "object", "properties": props, "required": ["action"]},
        },
    }


COMPUTER_USE_TOOL: dict[str, Any] = build_computer_use_tool("browser")

COMPACT_ACTION_REGEX = (
    r"(click\(\d{1,4},\d{1,4}\)"
    r"|double_click\(\d{1,4},\d{1,4}\)"
    r"|right_click\(\d{1,4},\d{1,4}\)"
    r"|hover\(\d{1,4},\d{1,4}\)"
    r"|drag\(\d{1,4},\d{1,4},\d{1,4},\d{1,4}\)"
    r"|type\(\d{1,4},\d{1,4},\"[^\"\\]{1,200}\"\)"
    r"|type\(\"[^\"\\]{1,200}\"\)"
    r"|key\([A-Za-z0-9_+\-]{1,32}\)"
    r"|scroll\(\d{1,4},\d{1,4},-?\d{1,4}\)"
    r"|wait\(\)"
    r"|done\(\))"
)

XML_TOOL_PREFILL = "<tool_call>\n<function=computer_use>\n<parameter=action>"

FLOAT_ROUND_SPEC = {
    "server_ms": 2,
    "ttft_ms": 2,
    "decode_ms": 2,
    "action_entropy": 4,
    "min_top1_prob": 4,
}


def build_system_prompt(action_format: str, os_hint: str) -> str:
    env_label = "macOS desktop" if os_hint == "macos" else "web browser viewport"
    mac_rule = (
        "\n4. On macOS, use action='open_app' with app='<AppName>' to focus or launch apps directly instead of cmd+tab or menu icons, and always use Cmd (never Ctrl/Alt) for macOS shortcuts (Cmd+L URL bar, Cmd+T new tab, Cmd+N new note)."
        if os_hint == "macos"
        else ""
    )
    core = (
        f"Environment: live {env_label}. Coordinates use a 0..1000 normalized grid (x=0 left, x=1000 right, y=0 top, y=1000 bottom).\n"
        "Operating principles:\n"
        "1. Ground both actions and any content you write strictly in what is visibly loaded on screen. Never guess coordinates for unseen elements or fill in unverified information from memory; if a target app is not visible, switch to or launch it first, and if content is still loading, wait until real data appears.\n"
        "2. Verify visual progress after every step. If a prior action had no visible effect or misfired, never repeat it unchanged; diagnose what happened from the current screen and switch strategy.\n"
        "3. Prefer direct native shortcuts over hunting through menus, aim clicks at the geometric center of controls, and terminate only once the full goal is visibly complete on screen."
        f"{mac_rule}"
    )
    if action_format == "compact":
        return (
            f"{core}\n"
            "Output ONLY one compact action with no surrounding text:\n"
            "click(x,y) | double_click(x,y) | right_click(x,y) | hover(x,y) | drag(x1,y1,x2,y2) | type(x,y,\"text\") | type(\"text\") | key(Name) | scroll(x,y,dy) | wait() | done()"
        )
    return (
        f"{core}\n"
        "Emit 1 to 3 chained computer_use tool calls in a single turn when the sequence is deterministic "
        "(for example key(['cmd','l']) + type(text='...', submit=true), or click + type(submit=true)), "
        "and stop after any action whose result needs visual verification."
    )


@dataclass(frozen=True)
class SessionConfig:
    width: int
    height: int
    instruction: str
    thinking: bool = False
    stateless_single_frame: bool = False
    action_format: str = "tool"
    os_hint: str = "browser"
    fold_threshold: int = 16
    fold_chunk: int = 10
    max_tokens_act: int = 192
    max_tokens_think: int = 1024


@dataclass(frozen=True)
class ActionResult:
    frame_id: int
    action: str
    x: int = 0
    y: int = 0
    norm_x: int = 0
    norm_y: int = 0
    end_x: int = 0
    end_y: int = 0
    norm_end_x: int = 0
    norm_end_y: int = 0
    text: str = ""
    replace: bool = False
    submit: bool = False
    app: str = ""
    key: str = ""
    scroll_dy: int = 0
    done: bool = False
    status: str = ""
    server_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    thinking_used: bool = False
    escalation_reason: str = ""
    revisit_count: int = 0
    action_entropy: float = 0.0
    min_top1_prob: float = 1.0
    prompt_text: str = ""
    reasoning: str = ""
    raw_output: str = ""
    raw_error: str = ""
    model_used: str = ""
    extra_actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, digits in FLOAT_ROUND_SPEC.items():
            data[key] = round(float(data[key]), digits)
        return data


class SessionBackend(Protocol):
    def open_session(self, session_id: str, config: SessionConfig) -> None: ...
    async def step(
        self,
        session_id: str,
        canvas_rgb: np.ndarray,
        frame_id: int,
        force_thinking: bool = False,
        env_state: str = "",
    ) -> ActionResult: ...
    def close_session(self, session_id: str) -> None: ...
    async def close(self) -> None: ...


def encode_jpeg_data_url(rgb: np.ndarray, quality: int = 90) -> str:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def norm_to_px(nx: float, ny: float, width: int, height: int) -> tuple[int, int, int, int]:
    cx = max(0.0, min(1000.0, nx))
    cy = max(0.0, min(1000.0, ny))
    return int(round((cx / 1000.0) * width)), int(round((cy / 1000.0) * height)), int(round(cx)), int(round(cy))


def parse_all_xml_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for fn_match in re.finditer(r"<function=computer_use>(.*?)</function>", text, re.DOTALL):
        body = fn_match.group(1)
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, re.DOTALL):
            key = pm.group(1).strip()
            raw_val = pm.group(2).strip()
            try:
                args[key] = json.loads(raw_val)
            except json.JSONDecodeError:
                args[key] = raw_val
        if "action" in args:
            calls.append(args)
    return calls


def parse_xml_tool_call(text: str) -> dict[str, Any] | None:
    calls = parse_all_xml_tool_calls(text)
    return calls[0] if calls else None


def parse_compact_action(text: str, width: int, height: int, frame_id: int) -> ActionResult | None:
    s = text.strip()
    m = re.search(r"\b(click|double_click|right_click|hover)\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)", s)
    if m:
        verb = "left_click" if m.group(1) == "click" else m.group(1)
        px, py, nx, ny = norm_to_px(float(m.group(2)), float(m.group(3)), width, height)
        return ActionResult(frame_id=frame_id, action=verb, x=px, y=py, norm_x=nx, norm_y=ny)
    m = re.search(r"\bdrag\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)", s)
    if m:
        px, py, nx, ny = norm_to_px(float(m.group(1)), float(m.group(2)), width, height)
        ex, ey, enx, eny = norm_to_px(float(m.group(3)), float(m.group(4)), width, height)
        return ActionResult(
            frame_id=frame_id,
            action="drag",
            x=px,
            y=py,
            norm_x=nx,
            norm_y=ny,
            end_x=ex,
            end_y=ey,
            norm_end_x=enx,
            norm_end_y=eny,
        )
    m = re.search(r'\btype\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*"([^"]*)"\s*\)', s)
    if m:
        px, py, nx, ny = norm_to_px(float(m.group(1)), float(m.group(2)), width, height)
        return ActionResult(frame_id=frame_id, action="type_at", x=px, y=py, norm_x=nx, norm_y=ny, text=m.group(3))
    m = re.search(r'\btype\(\s*"([^"]*)"\s*\)', s)
    if m:
        return ActionResult(frame_id=frame_id, action="type", text=m.group(1))
    m = re.search(r"\bkey\(\s*([A-Za-z0-9_+\-]+)\s*\)", s)
    if m:
        return ActionResult(frame_id=frame_id, action="key", key=m.group(1))
    m = re.search(r"\bscroll\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(-?\d{1,4})\s*\)", s)
    if m:
        px, py, nx, ny = norm_to_px(float(m.group(1)), float(m.group(2)), width, height)
        return ActionResult(frame_id=frame_id, action="scroll", x=px, y=py, norm_x=nx, norm_y=ny, scroll_dy=int(m.group(3)))
    if re.search(r"\bwait\(\s*\)", s):
        return ActionResult(frame_id=frame_id, action="wait")
    if re.search(r"\bdone\(\s*\)", s):
        return ActionResult(frame_id=frame_id, action="terminate", done=True, status="success")
    return None


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def parse_action_args(
    args: dict[str, Any],
    width: int,
    height: int,
    frame_id: int,
) -> ActionResult:
    act = str(args.get("action", "wait"))
    if act == "mouse_move":
        act = "hover"
    coord = args.get("coordinate")
    px_x, px_y, nx, ny = 0, 0, 0, 0
    has_coord = isinstance(coord, list) and len(coord) == 2
    if has_coord:
        px_x, px_y, nx, ny = norm_to_px(float(coord[0]), float(coord[1]), width, height)
    end_coord = args.get("end_coordinate") or args.get("to_coordinate")
    ex, ey, enx, eny = 0, 0, 0, 0
    if isinstance(end_coord, list) and len(end_coord) == 2:
        ex, ey, enx, eny = norm_to_px(float(end_coord[0]), float(end_coord[1]), width, height)
    if act == "type" and has_coord:
        act = "type_at"
    text = str(args.get("text") or "").replace("\\n", "\n")
    replace_flag = _as_bool(args.get("replace", False))
    submit_flag = _as_bool(args.get("submit", False))
    app_name = str(args.get("app") or (text if act == "open_app" else "")).strip()
    keys = args.get("keys")
    key = "+".join(str(k) for k in keys) if isinstance(keys, list) else str(keys or "")
    scroll_dy = int(round(float(args.get("pixels") or 0)))
    done = act == "terminate"
    status = str(args.get("status") or ("success" if done else ""))
    return ActionResult(
        frame_id=frame_id,
        action=act,
        x=px_x,
        y=px_y,
        norm_x=nx,
        norm_y=ny,
        end_x=ex,
        end_y=ey,
        norm_end_x=enx,
        norm_end_y=eny,
        text=text,
        replace=replace_flag,
        submit=submit_flag,
        app=app_name,
        key=key,
        scroll_dy=scroll_dy,
        done=done,
        status=status,
    )


def fold_old_screenshots(messages: list[dict[str, Any]], fold_threshold: int, fold_chunk: int) -> None:
    image_slots: list[tuple[int, int]] = []
    for m_idx, msg in enumerate(messages):
        content = msg.get("content")
        if msg.get("role") == "user" and isinstance(content, list):
            for p_idx, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    image_slots.append((m_idx, p_idx))
    if len(image_slots) <= fold_threshold:
        return
    for m_idx, p_idx in image_slots[:fold_chunk]:
        messages[m_idx]["content"][p_idx] = {"type": "text", "text": "[Image omitted]"}


def extract_plan_tail(reasoning: str, max_chars: int = 240) -> str:
    clean = " ".join(reasoning.strip().split())
    if not clean:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    tail = " ".join(sentences[-2:]) if len(sentences) >= 2 else clean
    return tail[-max_chars:].strip() if len(tail) > max_chars else tail


def format_action_summary(res: ActionResult) -> str:
    if res.action in ("left_click", "double_click", "right_click", "hover"):
        return f"{res.action}({res.norm_x},{res.norm_y})"
    if res.action == "drag":
        return f"drag({res.norm_x},{res.norm_y}->{res.norm_end_x},{res.norm_end_y})"
    if res.action == "type_at":
        rep = ",replace" if res.replace else ""
        return f"type_at({res.norm_x},{res.norm_y},{res.text[:32]!r}{rep})"
    if res.action == "type":
        rep = ",replace" if res.replace else ""
        return f"type({res.text[:32]!r}{rep})"
    if res.action == "open_app":
        return f"open_app({res.app!r})"
    if res.action == "key":
        return f"key({res.key})"
    if res.action == "scroll":
        return f"scroll({res.scroll_dy})"
    return res.action


def action_signature(res: ActionResult) -> tuple[Any, ...]:
    if res.action in ("left_click", "double_click", "right_click", "hover"):
        return (res.action, res.norm_x // 12, res.norm_y // 12)
    if res.action == "drag":
        return (res.action, res.norm_x // 12, res.norm_y // 12, res.norm_end_x // 12, res.norm_end_y // 12)
    if res.action in ("type", "type_at"):
        return (res.action, res.norm_x // 12, res.norm_y // 12, res.text)
    if res.action == "open_app":
        return ("open_app", res.app.lower())
    if res.action == "key":
        return (res.action, res.key.lower())
    if res.action == "scroll":
        return (res.action, 1 if res.scroll_dy >= 0 else -1)
    return (res.action,)


@dataclass
class _VLLMSession:
    config: SessionConfig
    sys_prompt: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    state_tracker: VisualStateTracker = field(default_factory=VisualStateTracker)
    step_count: int = 0
    last_entropy: float = 0.0
    pending_error: str = ""
    recent_actions: list[str] = field(default_factory=list)
    s2_plan_tail: str = ""
    last_action_sig: tuple[Any, ...] | None = None
    last_action_summary: str = ""
    repeat_streak: int = 0


def token_entropy_stats(logprob_items: list[dict[str, Any]]) -> tuple[float, float]:
    entropies: list[float] = []
    top1_probs: list[float] = []
    prev_was_digit = False
    for item in logprob_items:
        tok = str(item.get("token", ""))
        is_digit = tok.isdigit()
        skip = is_digit and prev_was_digit
        prev_was_digit = is_digit
        if skip:
            continue
        top = item.get("top_logprobs") or []
        if not top:
            continue
        probs = [math.exp(float(t["logprob"])) for t in top if "logprob" in t]
        if not probs:
            continue
        top1_probs.append(max(probs))
        rem = max(0.0, 1.0 - sum(probs))
        h = -sum(p * math.log(max(p, 1e-12)) for p in probs)
        if rem > 1e-6:
            h -= rem * math.log(rem)
        entropies.append(h)
    if not entropies:
        return 0.0, 1.0
    return float(max(entropies)), float(min(top1_probs))


class VLLMBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        s1_base_url: str | None = None,
        s1_model: str | None = None,
        s1_entropy_threshold: float = 0.85,
        jpeg_quality: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.s1_base_url = s1_base_url.rstrip("/") if s1_base_url else None
        self.s1_model = s1_model or None
        self._dual_model = bool(self.s1_base_url and self.s1_model)
        self.s1_entropy_threshold = s1_entropy_threshold
        self.jpeg_quality = jpeg_quality
        self._sessions: dict[str, _VLLMSession] = {}
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": "Bearer EMPTY"},
            timeout=120.0,
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
        )
        self._s1_client = (
            httpx.AsyncClient(
                base_url=self.s1_base_url,
                headers={"Authorization": "Bearer EMPTY"},
                timeout=120.0,
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
            )
            if self._dual_model and self.s1_base_url
            else None
        )

    async def close(self) -> None:
        await self._client.aclose()
        if self._s1_client is not None:
            await self._s1_client.aclose()

    def open_session(self, session_id: str, config: SessionConfig) -> None:
        sys_prompt = build_system_prompt(config.action_format, config.os_hint)
        self._sessions[session_id] = _VLLMSession(
            config=config,
            sys_prompt=sys_prompt,
            messages=[{"role": "system", "content": sys_prompt}],
        )

    def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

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
        revisits = sess.state_tracker.observe(canvas_rgb)
        step_changed = sess.state_tracker.last_step_changed_frac

        escalation_reason = ""
        if sess.pending_error and not cfg.stateless_single_frame:
            escalation_reason = "parse_recovery"
        elif sess.repeat_streak >= 2 and not cfg.stateless_single_frame:
            escalation_reason = f"action_repeat:{sess.repeat_streak}"
        elif revisits >= 2 and not cfg.stateless_single_frame:
            escalation_reason = f"state_revisit:{revisits}"
        elif sess.last_entropy >= self.s1_entropy_threshold and not cfg.stateless_single_frame:
            escalation_reason = f"high_entropy:{sess.last_entropy:.2f}"
        elif force_thinking or (
            self._dual_model
            and not cfg.stateless_single_frame
            and sess.step_count > 0
            and step_changed >= 0.45
        ):
            escalation_reason = "transition"
        elif sess.step_count == 0 and not cfg.stateless_single_frame and (cfg.os_hint == "macos" or self._dual_model):
            escalation_reason = "initial_plan"

        use_thinking = cfg.thinking or bool(escalation_reason)
        use_s1_model = self._dual_model and (not use_thinking)
        active_client = self._s1_client if (use_s1_model and self._s1_client is not None) else self._client
        active_model = self.s1_model if (use_s1_model and self.s1_model) else self.model
        img_url = await asyncio.to_thread(encode_jpeg_data_url, canvas_rgb, self.jpeg_quality)

        env_prefix = f"[{env_state.strip()}]\n" if env_state.strip() else ""
        appended_user_to_history = False
        if cfg.stateless_single_frame:
            user_suffix = "Emit one compact action." if compact else "Emit one computer_use call."
            prompt_text = f"{env_prefix}Task: {cfg.instruction}\n{user_suffix}"
            request_messages: list[dict[str, Any]] = [
                {"role": "system", "content": sess.sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
        elif use_s1_model:
            parts = [f"{env_prefix}Task: {cfg.instruction}"]
            if sess.recent_actions:
                parts.append(f"Recent actions: {' -> '.join(sess.recent_actions[-3:])}")
            if sess.s2_plan_tail:
                parts.append(f"Current plan: {sess.s2_plan_tail}")
            parts.append("Emit the next compact action." if compact else "Emit the next computer_use call.")
            prompt_text = "\n".join(parts)
            request_messages = [
                {"role": "system", "content": sess.sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
        else:
            fold_old_screenshots(sess.messages, cfg.fold_threshold, cfg.fold_chunk)
            if sess.step_count == 0:
                prompt_text = f"{env_prefix}Task: {cfg.instruction}"
            elif sess.repeat_streak >= 2:
                alt_hint = (
                    " (for example open_app to switch/launch apps, or a different control)"
                    if cfg.os_hint == "macos"
                    else " (click a different control, scroll, or use a keyboard shortcut)"
                )
                prompt_text = (
                    f"{env_prefix}Action loop detected: you already ran {sess.last_action_summary} "
                    f"{sess.repeat_streak} times in a row without advancing the task. "
                    f"Do NOT repeat that action; pick a different strategy{alt_hint}."
                )
            elif revisits >= 2:
                prompt_text = (
                    f"{env_prefix}Screen appears unchanged after {sess.last_action_summary or 'the last action'} "
                    f"({revisits} prior matches). Verify whether the screen already reflects your action "
                    "(such as a moved cursor or loading tab) before changing strategy."
                )
            else:
                base_next = "Next action." if compact else "Current screen. Emit the next computer_use call."
                prompt_text = f"{env_prefix}{base_next}"
            if sess.pending_error:
                prompt_text = f"{sess.pending_error}\n{prompt_text}"
                sess.pending_error = ""
            sess.messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            )
            appended_user_to_history = True
            request_messages = sess.messages

        use_xml_jump = (not compact) and (not use_thinking)
        payload_messages = (
            [*request_messages, {"role": "assistant", "content": XML_TOOL_PREFILL}]
            if use_xml_jump
            else request_messages
        )
        stuck_level = max(revisits, sess.repeat_streak)
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": payload_messages,
            "max_tokens": cfg.max_tokens_think if use_thinking else (32 if compact else cfg.max_tokens_act),
            "temperature": 0.4 if stuck_level >= 2 else 0.0,
            "logprobs": True,
            "top_logprobs": 5,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {
                "enable_thinking": use_thinking,
                "preserve_thinking": True,
            },
        }
        if stuck_level >= 2:
            payload["presence_penalty"] = 0.4
        if compact:
            if not use_thinking:
                payload["structured_outputs"] = {"regex": COMPACT_ACTION_REGEX}
        else:
            payload["tools"] = [build_computer_use_tool(cfg.os_hint)]
            if use_xml_jump:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False
                if cfg.stateless_single_frame:
                    payload["stop"] = ["</function>"]

        req_t0 = time.perf_counter()
        first_tok_at: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_accum: dict[int, dict[str, Any]] = {}
        logprob_items: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        async with active_client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                if "error" in chunk:
                    raise RuntimeError(f"Backend stream error: {chunk['error']}")
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens", 0))
                    completion_tokens = int(usage.get("completion_tokens", 0))
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = int(details.get("cached_tokens", 0))
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                lp = (choices[0].get("logprobs") or {}).get("content") or []
                if lp:
                    logprob_items.extend(lp)
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                reas = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if (txt or reas or tcs) and first_tok_at is None:
                    first_tok_at = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                if reas:
                    reasoning_parts.append(reas)
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tool_accum.setdefault(idx, {"id": f"call_{idx}", "name": "", "args": []})
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["args"].append(str(fn["arguments"]))

        t_end = time.perf_counter()
        ttft_ms = ((first_tok_at - req_t0) * 1000.0) if first_tok_at is not None else ((t_end - req_t0) * 1000.0)
        decode_ms = max(0.0, (t_end - req_t0) * 1000.0 - ttft_ms)
        server_ms = (t_end - t_start) * 1000.0

        action_entropy, min_top1_prob = token_entropy_stats(logprob_items)
        sess.last_entropy = 0.0 if use_thinking else action_entropy

        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts).strip()
        if use_thinking and reasoning:
            sess.s2_plan_tail = extract_plan_tail(reasoning)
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
            "model_used": active_model,
        }

        if compact:
            parsed_compact = parse_compact_action(content, cfg.width, cfg.height, frame_id)
            if not cfg.stateless_single_frame:
                if parsed_compact is not None:
                    if not appended_user_to_history:
                        sess.messages.append({"role": "user", "content": f"{env_prefix}[S1 observation]"})
                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if reasoning:
                        assistant_msg["reasoning_content"] = reasoning
                    sess.messages.append(assistant_msg)
                    sess.recent_actions.append(format_action_summary(parsed_compact))
                    sess.recent_actions = sess.recent_actions[-3:]
                    sess.step_count += 1
                else:
                    if appended_user_to_history:
                        sess.messages.pop()
                    sess.pending_error = (
                        "Previous response ended without a valid compact action. "
                        "Keep reasoning brief and output one compact action."
                    )
            else:
                sess.step_count += 1
            base = parsed_compact or ActionResult(
                frame_id=frame_id,
                action="wait",
                raw_error=f"unparsed_compact:{content[:120]}",
            )
            return replace(base, raw_output=content, **telemetry)

        parsed_calls: list[tuple[str, dict[str, Any]]] = []
        raw_error = ""
        raw_tool_str = ""

        if tool_accum:
            raw_parts: list[str] = []
            for idx in sorted(tool_accum):
                entry = tool_accum[idx]
                arg_str = "".join(entry["args"])
                raw_parts.append(arg_str)
                try:
                    candidate = json.loads(arg_str)
                    if isinstance(candidate, dict) and "action" in candidate:
                        parsed_calls.append((entry["id"], candidate))
                except json.JSONDecodeError as exc:
                    if not raw_error:
                        raw_error = f"invalid_tool_json:{exc}"
            raw_tool_str = " | ".join(raw_parts)
        if not parsed_calls:
            if use_xml_jump:
                xml_source = f"{XML_TOOL_PREFILL}{content}"
                if "</function>" not in xml_source:
                    xml_source += "\n</function>\n</tool_call>"
            else:
                xml_source = content
            for idx, call_args in enumerate(parse_all_xml_tool_calls(xml_source)):
                parsed_calls.append((f"call_{sess.step_count}_{idx}", call_args))
        parsed_calls = parsed_calls[:4]
        if not parsed_calls and not raw_error:
            raw_error = f"missing_tool_call:{content[:120]}"

        if parsed_calls:
            action_objs = [parse_action_args(c_args, cfg.width, cfg.height, frame_id) for _, c_args in parsed_calls]
            base = action_objs[0]
            if len(action_objs) > 1 and not base.done:
                extras: list[dict[str, Any]] = []
                for extra_act in action_objs[1:]:
                    if extra_act.done:
                        break
                    extras.append(extra_act.to_dict())
                if extras:
                    base = replace(base, extra_actions=extras)
        else:
            base = ActionResult(frame_id=frame_id, action="wait", raw_error=raw_error)

        if not cfg.stateless_single_frame:
            if parsed_calls:
                if not appended_user_to_history:
                    sess.messages.append({"role": "user", "content": f"{env_prefix}[S1 observation]"})
                assistant_msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "computer_use",
                                "arguments": json.dumps(c_args, separators=(",", ":")),
                            },
                        }
                        for cid, c_args in parsed_calls
                    ],
                }
                if reasoning:
                    assistant_msg["reasoning_content"] = reasoning
                sess.messages.append(assistant_msg)
                sig = action_signature(base)
                if len(parsed_calls) == 1 and sig == sess.last_action_sig and base.action != "scroll":
                    sess.repeat_streak += 1
                else:
                    sess.last_action_sig = sig
                    sess.repeat_streak = 1
                chain_summary = " + ".join(
                    format_action_summary(parse_action_args(c_args, cfg.width, cfg.height, frame_id))
                    for _, c_args in parsed_calls
                )
                sess.last_action_summary = chain_summary
                sess.recent_actions.append(chain_summary)
                sess.recent_actions = sess.recent_actions[-3:]
                for idx, (cid, c_args) in enumerate(parsed_calls):
                    tool_feedback = (
                        f"Repeated {sess.last_action_summary} ({sess.repeat_streak}x); verify screen changed before repeating."
                        if (idx == 0 and sess.repeat_streak >= 2)
                        else f"Dispatched {c_args.get('action')}."
                    )
                    sess.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": "computer_use",
                            "content": tool_feedback,
                        }
                    )
            else:
                if appended_user_to_history:
                    sess.messages.pop()
                sess.pending_error = (
                    f"Previous response failed ({raw_error or 'missing tool call'}). "
                    "Keep reasoning brief and emit one valid computer_use tool call."
                )

        if parsed_calls or cfg.stateless_single_frame:
            sess.step_count += 1
        return replace(base, raw_output=raw_tool_str or content, **telemetry)


UI_MATE_TOOLS_DEF: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": (
            "Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
            "* The screen's resolution is 1000x1000.\n"
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element.\n"
            "* Some applications or web pages take time to load; wait if content is still loading."
        ),
        "parameters": {
            "properties": {
                "action": {
                    "description": (
                        "* `left_click`: Click left mouse button at (x, y).\n"
                        "* `right_click`: Click right mouse button at (x, y).\n"
                        "* `middle_click`: Click middle mouse button at (x, y).\n"
                        "* `double_click`: Double-click at (x, y).\n"
                        "* `triple_click`: Triple-click at (x, y).\n"
                        "* `drag`: Click and drag from current cursor position to (x, y).\n"
                        "* `mouse_move`: Move cursor to (x, y) without clicking.\n"
                        "* `type`: Type a string of text.\n"
                        "* `hotkey`: Press a key combination (e.g., [\"cmd\", \"l\"] on macOS or [\"ctrl\", \"c\"]).\n"
                        "* `press`: Press a single key or sequence of keys (e.g., [\"enter\"], [\"backspace\"]).\n"
                        "* `scroll`: Scroll vertically (positive for up, negative for down) by pixels.\n"
                        "* `wait`: Pause execution.\n"
                        "* `call_user`: Ask user or declare infeasible.\n"
                        "* `finished`: Terminate the task with status 'success' or 'failure'."
                    ),
                    "enum": [
                        "left_click",
                        "right_click",
                        "middle_click",
                        "double_click",
                        "triple_click",
                        "drag",
                        "mouse_move",
                        "type",
                        "hotkey",
                        "press",
                        "scroll",
                        "wait",
                        "call_user",
                        "finished",
                    ],
                    "type": "string",
                },
                "coordinate": {"description": "The (x, y) coordinates (0-999).", "type": "array"},
                "text": {"description": "Text to type or message to user.", "type": "string"},
                "keys": {"description": "Array of key names (e.g. ['enter'], ['cmd', 'space']).", "type": "array"},
                "pixels": {"description": "Number of pixels to scroll.", "type": "number"},
                "direction": {"type": "string", "enum": ["vertical", "horizontal"]},
                "time": {"description": "Seconds to wait.", "type": "number"},
                "status": {"type": "string", "enum": ["success", "failure"]},
            },
            "required": ["action"],
            "type": "object",
        },
    },
}


def build_ui_mate_system_prompt(os_hint: str) -> str:
    os_note = (
        "Platform: macOS desktop (use Cmd shortcuts like ['cmd', 'space'], ['cmd', 'l'], ['cmd', 't'], ['cmd', 'n'])."
        if os_hint == "macos"
        else "Platform: web browser viewport."
    )
    return (
        "You are a helpful GUI agent.\n"
        f"{os_note}\n"
        "Ground both actions and written text strictly in what is visibly loaded on screen; never fabricate facts from memory.\n\n"
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n"
        f"{json.dumps(UI_MATE_TOOLS_DEF)}\n"
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters (including coordinate for clicks/drag/mouse_move, text for type, keys for hotkey/press) MUST be specified\n"
        "- You may provide optional reasoning before the function call, but NOT after\n\n"
        "# Response format\n\n"
        "Response format for every step:\n"
        "1) Thought: A single <think>...</think> block assessing progress and planning the next action.\n"
        "2) Action: A single <action>...</action> block with a concise one-sentence imperative.\n"
        "3) Tool Execution: One or more <tool_call>...</tool_call> blocks.\n"
        "Rules:\n"
        "- Output strictly in the order: <think>...</think>, <action>...</action>, <tool_call>...</tool_call>.\n"
        "- Always include <parameter=coordinate>[x, y]</parameter> on every click, mouse_move, and drag call.\n"
        "- When the task is visibly complete, use action=finished with status=success."
    )


def _norm_uimate_xy(coord: Any, width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(coord, list) or len(coord) < 2:
        return 0, 0, 0, 0
    nx = max(0.0, min(999.0, float(coord[0])))
    ny = max(0.0, min(999.0, float(coord[1])))
    return int(round(nx * width / 999.0)), int(round(ny * height / 999.0)), int(round(nx)), int(round(ny))


def _translate_ui_mate_call(
    params: dict[str, Any],
    width: int,
    height: int,
    frame_id: int,
    last_xy: tuple[int, int, int, int],
) -> tuple[list[ActionResult], tuple[int, int, int, int]]:
    act = str(params.get("action", "wait")).strip().lower()
    px, py, nx, ny = _norm_uimate_xy(params.get("coordinate"), width, height)
    has_coord = isinstance(params.get("coordinate"), list) and len(params.get("coordinate")) >= 2

    if act in ("left_click", "click", "right_click", "double_click", "mouse_move", "hover"):
        mapped = "left_click" if act == "click" else ("hover" if act == "mouse_move" else act)
        new_last = (px, py, nx, ny) if has_coord else last_xy
        return [ActionResult(frame_id=frame_id, action=mapped, x=new_last[0], y=new_last[1], norm_x=new_last[2], norm_y=new_last[3])], new_last
    if act == "triple_click":
        new_last = (px, py, nx, ny) if has_coord else last_xy
        return [
            ActionResult(frame_id=frame_id, action="double_click", x=new_last[0], y=new_last[1], norm_x=new_last[2], norm_y=new_last[3]),
            ActionResult(frame_id=frame_id, action="left_click", x=new_last[0], y=new_last[1], norm_x=new_last[2], norm_y=new_last[3]),
        ], new_last
    if act == "drag":
        sx, sy, snx, sny = last_xy
        ex, ey, enx, eny = (px, py, nx, ny) if has_coord else last_xy
        return [
            ActionResult(
                frame_id=frame_id,
                action="drag",
                x=sx,
                y=sy,
                norm_x=snx,
                norm_y=sny,
                end_x=ex,
                end_y=ey,
                norm_end_x=enx,
                norm_end_y=eny,
            )
        ], (ex, ey, enx, eny)
    if act == "type":
        text = str(params.get("text") or "").replace("\\n", "\n")
        return [ActionResult(frame_id=frame_id, action="type", text=text)], last_xy
    if act == "hotkey":
        raw_keys = params.get("keys") or []
        if isinstance(raw_keys, str):
            raw_keys = [k.strip() for k in raw_keys.split("+") if k.strip()]
        norm_keys = [str(k).strip().lower() for k in raw_keys if str(k).strip()]
        combo = "+".join(norm_keys)
        return [ActionResult(frame_id=frame_id, action="key", key=combo)], last_xy
    if act == "press":
        raw_keys = params.get("keys") or []
        if isinstance(raw_keys, str):
            raw_keys = [raw_keys]
        out = [ActionResult(frame_id=frame_id, action="key", key=str(k).strip().lower()) for k in raw_keys if str(k).strip()]
        return out or [ActionResult(frame_id=frame_id, action="wait")], last_xy
    if act in ("scroll", "sroll"):
        dy = int(round(float(params.get("pixels") or 0)))
        cx, cy, cnx, cny = (px, py, nx, ny) if has_coord else last_xy
        return [ActionResult(frame_id=frame_id, action="scroll", x=cx, y=cy, norm_x=cnx, norm_y=cny, scroll_dy=dy)], last_xy
    if act in ("finished", "terminate", "call_user"):
        status = str(params.get("status") or ("failure" if act == "call_user" else "success")).lower()
        return [ActionResult(frame_id=frame_id, action="terminate", done=True, status=status)], last_xy
    return [ActionResult(frame_id=frame_id, action="wait")], last_xy


def parse_ui_mate_response(
    response: str,
    width: int,
    height: int,
    frame_id: int,
    last_xy: tuple[int, int, int, int],
) -> tuple[ActionResult, str, tuple[int, int, int, int]]:
    think_m = re.search(r"<think>(.*?)</think>", response, re.DOTALL | re.IGNORECASE)
    if think_m:
        reasoning = think_m.group(1).strip()
    elif "</think>" in response:
        reasoning = response.split("</think>", 1)[0].strip()
    else:
        reasoning = ""
    calls: list[dict[str, Any]] = []
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL):
        parsed = parse_xml_tool_call(m.group(1))
        if parsed is not None:
            calls.append(parsed)
    if not calls:
        single = parse_xml_tool_call(response)
        if single is not None:
            calls.append(single)
    if not calls:
        return ActionResult(frame_id=frame_id, action="wait", raw_error=f"uimate_no_tool_call:{response[:120]}"), reasoning, last_xy

    actions: list[ActionResult] = []
    cur_xy = last_xy
    for call in calls:
        step_acts, cur_xy = _translate_ui_mate_call(call, width, height, frame_id, cur_xy)
        actions.extend(step_acts)
    first = actions[0]
    if len(actions) > 1 and not first.done:
        extras = [a.to_dict() for a in actions[1:] if not a.done]
        first = replace(first, extra_actions=extras)
    return first, reasoning, cur_xy


@dataclass
class _UIMateSession:
    config: SessionConfig
    sys_prompt: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    state_tracker: VisualStateTracker = field(default_factory=VisualStateTracker)
    last_xy: tuple[int, int, int, int] = (0, 0, 0, 0)
    step_count: int = 0


class UIMateBackend:
    def __init__(self, base_url: str, model: str, images_to_keep: int = 5, jpeg_quality: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.images_to_keep = images_to_keep
        self.jpeg_quality = jpeg_quality
        self._sessions: dict[str, _UIMateSession] = {}
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": "Bearer EMPTY"},
            timeout=120.0,
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )

    async def close(self) -> None:
        await self._client.aclose()

    def open_session(self, session_id: str, config: SessionConfig) -> None:
        sys_prompt = build_ui_mate_system_prompt(config.os_hint)
        self._sessions[session_id] = _UIMateSession(
            config=config,
            sys_prompt=sys_prompt,
            messages=[{"role": "system", "content": [{"type": "text", "text": sys_prompt}]}],
        )

    def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _collapse_images(self, messages: list[dict[str, Any]]) -> None:
        slots: list[tuple[int, int]] = []
        for m_idx, msg in enumerate(messages):
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for p_idx, part in enumerate(msg["content"]):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        slots.append((m_idx, p_idx))
        excess = len(slots) - self.images_to_keep
        if excess <= 0:
            return
        for m_idx, p_idx in slots[1 : 1 + excess]:
            messages[m_idx]["content"][p_idx] = {"type": "text", "text": "This screenshot has been collapsed."}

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
        revisits = sess.state_tracker.observe(canvas_rgb)
        img_url = await asyncio.to_thread(encode_jpeg_data_url, canvas_rgb, self.jpeg_quality)
        env_line = f"[{env_state.strip()}]\n" if env_state.strip() else ""

        if cfg.stateless_single_frame:
            prompt_text = (
                f"{env_line}\nPlease generate the next move according to the UI screenshot and instruction.\n\n"
                f"Instruction: {cfg.instruction}\n\nPrevious actions:\nNone"
            )
            request_messages: list[dict[str, Any]] = [
                {"role": "system", "content": [{"type": "text", "text": sess.sys_prompt}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
        else:
            if sess.step_count == 0:
                prompt_text = (
                    f"{env_line}\nPlease generate the next move according to the UI screenshot, "
                    f"instruction and previous actions.\n\nInstruction: {cfg.instruction}\n\nPrevious actions:\nNone"
                )
                user_content: list[dict[str, Any]] = [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": prompt_text},
                ]
            else:
                suffix = f"\n{env_line}</tool_response>" if env_line else "\n</tool_response>"
                prompt_text = env_line.strip() or "<tool_response>"
                user_content = [
                    {"type": "text", "text": "<tool_response>\n"},
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": suffix},
                ]
            sess.messages.append({"role": "user", "content": user_content})
            self._collapse_images(sess.messages)
            request_messages = sess.messages

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
            "max_tokens": 1024,
            "temperature": 0.3 if revisits >= 2 else 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        req_t0 = time.perf_counter()
        first_tok_at: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                if "error" in chunk:
                    raise RuntimeError(f"UIMate stream error: {chunk['error']}")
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
                txt = delta.get("content") or ""
                reas = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or reas) and first_tok_at is None:
                    first_tok_at = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                if reas:
                    reasoning_parts.append(reas)

        t_end = time.perf_counter()
        ttft_ms = ((first_tok_at - req_t0) * 1000.0) if first_tok_at is not None else ((t_end - req_t0) * 1000.0)
        decode_ms = max(0.0, (t_end - req_t0) * 1000.0 - ttft_ms)
        server_ms = (t_end - t_start) * 1000.0

        content = "".join(content_parts).strip()
        streamed_reas = "".join(reasoning_parts).strip()
        full_text = f"<think>\n{streamed_reas}\n</think>\n{content}" if (streamed_reas and "<think>" not in content) else content
        base, parsed_reas, new_xy = parse_ui_mate_response(full_text, cfg.width, cfg.height, frame_id, sess.last_xy)
        sess.last_xy = new_xy

        if not cfg.stateless_single_frame:
            if not base.raw_error:
                sess.messages.append({"role": "assistant", "content": [{"type": "text", "text": full_text}]})
            else:
                sess.messages.pop()
        sess.step_count += 1

        return replace(
            base,
            server_ms=server_ms,
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            thinking_used=bool(parsed_reas or streamed_reas),
            revisit_count=revisits,
            prompt_text=prompt_text,
            reasoning=parsed_reas or streamed_reas,
            raw_output=content,
            model_used=self.model,
        )


class MockTargetBackend:
    def open_session(self, session_id: str, config: SessionConfig) -> None:
        pass

    def close_session(self, session_id: str) -> None:
        pass

    async def close(self) -> None:
        pass

    async def step(
        self,
        session_id: str,
        canvas_rgb: np.ndarray,
        frame_id: int,
        force_thinking: bool = False,
        env_state: str = "",
    ) -> ActionResult:
        t0 = time.perf_counter()
        red_mask = (
            (canvas_rgb[:, :, 0] > 200)
            & (canvas_rgb[:, :, 1] < 90)
            & (canvas_rgb[:, :, 2] < 90)
        )
        ys, xs = np.nonzero(red_mask)
        ms = (time.perf_counter() - t0) * 1000.0
        if len(xs) > 40:
            return ActionResult(
                frame_id=frame_id,
                action="left_click",
                x=int(np.mean(xs)),
                y=int(np.mean(ys)),
                server_ms=ms,
                ttft_ms=ms,
                decode_ms=0.0,
            )
        green_mask = (
            (canvas_rgb[:, :, 0] < 60)
            & (canvas_rgb[:, :, 1] > 170)
            & (canvas_rgb[:, :, 2] < 120)
        )
        if int(green_mask.sum()) > 500:
            return ActionResult(
                frame_id=frame_id,
                action="terminate",
                done=True,
                status="success",
                server_ms=ms,
                ttft_ms=ms,
            )
        return ActionResult(frame_id=frame_id, action="wait", server_ms=ms, ttft_ms=ms)
