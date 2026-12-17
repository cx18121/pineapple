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

from pineapple.pframe import RegionBox, resolve_region_coordinate
from pineapple.protocol import VisualStateTracker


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
        "pixels": {"type": "number", "description": "Scroll delta in pixels (e.g. -500 scrolls down half a page, 500 scrolls up)."},
        "status": {"type": "string", "enum": ["success", "failure"]},
        "result": {"type": "string", "description": "Optional final answer or extracted data to return when calling terminate."},
    }
    if os_hint == "macos":
        actions.insert(-2, "open_app")
        props["app"] = {"type": "string", "description": "macOS app name to focus or launch directly (e.g. Helium, Notes, Spotify)."}
    else:
        actions.insert(-2, "goto")
        actions.insert(-2, "go_back")
        props["url"] = {"type": "string", "description": "URL to navigate to directly with action='goto'."}
    return {
        "type": "function",
        "function": {
            "name": "computer_use",
            "description": "Control the screen with mouse and keyboard on a 0..1000 normalized coordinate grid.",
            "parameters": {"type": "object", "properties": props, "required": ["action"]},
        },
    }


COMPUTER_USE_TOOL: dict[str, Any] = build_computer_use_tool("browser")

_PT_PAT = r"(?:@\d{1,2}:\d{1,4},\d{1,4}|\d{1,4},\d{1,4})"
COMPACT_ACTION_REGEX = (
    rf"(click\({_PT_PAT}\)"
    rf"|dbl\({_PT_PAT}\)"
    rf"|triple\({_PT_PAT}\)"
    rf"|rclick\({_PT_PAT}\)"
    rf"|hover\({_PT_PAT}\)"
    rf"|drag\({_PT_PAT},{_PT_PAT}\)"
    rf"|scroll\({_PT_PAT},\"(up|down|left|right)\"(,\d{{1,2}})?\)"
    rf"|type\(\"[^\"\\]{{1,200}}\"(,(enter|clear|submit|replace)=[01]){{0,2}}\)"
    rf"|key\(\"[^\"\\]{{1,32}}\"\)"
    rf"|goto\(\"[^\"\\]{{1,200}}\"\)"
    rf"|back\(\)"
    rf"|app\(\"[^\"\\]{{1,64}}\"\)"
    rf"|wait\((\d{{1,2}}(\.\d)?)?\)"
    rf"|done\((\"[^\"\\]{{0,200}}\")?\)"
    rf"|fail\(\"[^\"\\]{{0,200}}\"\))"
)

XML_TOOL_PREFILL = "<tool_call>\n<function=computer_use>\n<parameter=action>"

FLOAT_ROUND_SPEC = {
    "server_ms": 2,
    "ttft_ms": 2,
    "decode_ms": 2,
    "action_entropy": 4,
    "min_top1_prob": 4,
}


def build_system_prompt(action_format: str, os_hint: str, pframe_mode: str = "off") -> str:
    env_label = "macOS desktop" if os_hint == "macos" else "web browser viewport"
    mac_rule = (
        (
            '\n4. On macOS, use app("AppName") to focus or launch apps directly instead of cmd+tab or menu icons, '
            "and always use Cmd (never Ctrl/Alt) for macOS shortcuts (cmd+l URL bar, cmd+t new tab, cmd+n new note)."
            if action_format == "compact"
            else "\n4. On macOS, use action='open_app' with app='<AppName>' to focus or launch apps directly instead of cmd+tab or menu icons, and always use Cmd (never Ctrl/Alt) for macOS shortcuts (Cmd+L URL bar, Cmd+T new tab, Cmd+N new note)."
        )
        if os_hint == "macos"
        else ""
    )
    pframe_rule = ""
    if pframe_mode == "multiregion":
        if action_format == "compact":
            pframe_rule = (
                "\nWhen changed crops Region @1..@N are shown instead of a full screen, "
                "always prefix coordinates with @r: for Region @r's own 0..1000 crop (e.g. click(@1:500,300)) "
                "or @0: for the latest full screen (e.g. click(@0:966,36))."
            )
        else:
            pframe_rule = (
                "\nWhen changed region crops R1..RN are shown instead of a full screen, "
                "emit coordinate=[r, x, y] in region r's 0..1000 frame (or [x, y] for coordinates on the latest full keyframe)."
            )
    core = (
        f"Environment: live {env_label}. Coordinates use a 0..1000 normalized grid (x=0 left, x=1000 right, y=0 top, y=1000 bottom).\n"
        "Operating principles:\n"
        "1. Ground both actions and any content you write strictly in what is visibly loaded on screen. Never guess coordinates for unseen elements or fill in unverified information from memory; if a target app is not visible, switch to or launch it first, and if content is still loading, wait until real data appears.\n"
        "2. Verify visual progress after every step. If a prior action had no visible effect or misfired, never repeat it unchanged; diagnose what happened from the current screen and switch strategy.\n"
        "3. Prefer direct native shortcuts over hunting through menus, aim clicks at the geometric center of controls, and terminate only once the full goal is visibly complete on screen."
        f"{mac_rule}{pframe_rule}"
    )
    if action_format == "compact":
        os_verbs = ' | app("Name")' if os_hint == "macos" else ' | goto("url") | back()'
        return (
            f"{core}\n"
            "Output ONLY 1 to 4 semicolon-separated actions on ONE line with numeric coordinates and no surrounding text "
            '(chain deterministic steps like click(500,240); type("user"); key("Tab"); type("pass",enter=1) and stop when visual verification is needed):\n'
            f'click(x,y) | dbl(x,y) | triple(x,y) | rclick(x,y) | hover(x,y) | drag(x1,y1,x2,y2) | scroll(x,y,"up"|"down"|"left"|"right",n) | type("text",enter=0,clear=0) | key("combo"){os_verbs} | wait(sec) | done("result") | fail("reason")'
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
    rollover_token_limit: int = 48_000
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
    url: str = ""
    key: str = ""
    scroll_dx: int = 0
    scroll_dy: int = 0
    wait_s: float = 0.0
    done: bool = False
    status: str = ""
    result: str = ""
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


def _split_compact_chain(text: str) -> list[str]:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    parts: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in line:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and quote is not None:
            cur.append(ch)
            escaped = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            cur.append(ch)
            continue
        if ch == ";" and quote is None:
            seg = "".join(cur).strip()
            if seg:
                parts.append(seg)
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


_PT_RE = r"(?:@(\d{1,2})\s*[:(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?|(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?))"


def _resolve_point_groups(
    reg_s: str | None,
    rx_s: str | None,
    ry_s: str | None,
    gx_s: str | None,
    gy_s: str | None,
    width: int,
    height: int,
    regions: list[RegionBox] | tuple[RegionBox, ...],
) -> tuple[int, int, int, int]:
    if reg_s is not None:
        px, py, nx, ny, _ = resolve_region_coordinate(
            [int(reg_s), float(rx_s or 0.0), float(ry_s or 0.0)], regions, width, height
        )
        return px, py, nx, ny
    return norm_to_px(float(gx_s or 0.0), float(gy_s or 0.0), width, height)


def _parse_single_compact(
    seg: str,
    width: int,
    height: int,
    frame_id: int,
    regions: list[RegionBox] | tuple[RegionBox, ...] = (),
) -> ActionResult | None:
    s = seg.strip()
    if not s:
        return None
    m = re.match(r"^(rc|rdbl|rtriple|rrclick|rhover)\(\s*(\d{1,2})\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$", s)
    if m:
        verb_map = {
            "rc": "left_click",
            "rdbl": "double_click",
            "rtriple": "triple_click",
            "rrclick": "right_click",
            "rhover": "hover",
        }
        verb = verb_map[m.group(1)]
        px, py, nx, ny, _ = resolve_region_coordinate(
            [int(m.group(2)), float(m.group(3)), float(m.group(4))], regions, width, height
        )
        return ActionResult(frame_id=frame_id, action=verb, x=px, y=py, norm_x=nx, norm_y=ny)
    m = re.match(rf"^(click|dbl|double_click|triple|triple_click|rclick|right_click|hover)\(\s*{_PT_RE}\s*\)$", s)
    if m:
        verb_map = {
            "click": "left_click",
            "dbl": "double_click",
            "triple": "triple_click",
            "rclick": "right_click",
        }
        verb = verb_map.get(m.group(1), m.group(1))
        px, py, nx, ny = _resolve_point_groups(
            m.group(2), m.group(3), m.group(4), m.group(5), m.group(6), width, height, regions
        )
        return ActionResult(frame_id=frame_id, action=verb, x=px, y=py, norm_x=nx, norm_y=ny)
    m = re.match(rf"^drag\(\s*{_PT_RE}\s*,\s*{_PT_RE}\s*\)$", s)
    if m:
        px, py, nx, ny = _resolve_point_groups(
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), width, height, regions
        )
        ex, ey, enx, eny = _resolve_point_groups(
            m.group(6), m.group(7), m.group(8), m.group(9), m.group(10), width, height, regions
        )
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
    m = re.match(rf'^type\(\s*{_PT_RE}\s*,\s*"((?:\\.|[^"\\])*)"(.*)\)$', s)
    if m:
        px, py, nx, ny = _resolve_point_groups(
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), width, height, regions
        )
        txt = m.group(6).replace('\\"', '"').replace("\\n", "\n")
        flags = m.group(7)
        sub = bool(re.search(r"(?:enter|submit)\s*=\s*(1|true)", flags, re.I))
        rep = bool(re.search(r"(?:clear|replace)\s*=\s*(1|true)", flags, re.I))
        return ActionResult(frame_id=frame_id, action="type_at", x=px, y=py, norm_x=nx, norm_y=ny, text=txt, submit=sub, replace=rep)
    m = re.match(r'^type\(\s*"((?:\\.|[^"\\])*)"(.*)\)$', s)
    if m:
        txt = m.group(1).replace('\\"', '"').replace("\\n", "\n")
        flags = m.group(2)
        sub = bool(re.search(r"(?:enter|submit)\s*=\s*(1|true)", flags, re.I))
        rep = bool(re.search(r"(?:clear|replace)\s*=\s*(1|true)", flags, re.I))
        return ActionResult(frame_id=frame_id, action="type", text=txt, submit=sub, replace=rep)
    m = re.match(r"""^key\(\s*["']?([A-Za-z0-9_+\- ]+)["']?\s*\)$""", s)
    if m:
        return ActionResult(frame_id=frame_id, action="key", key=m.group(1).strip())
    m = re.match(rf"""^scroll\(\s*{_PT_RE}\s*,\s*["']?(up|down|left|right)["']?(?:\s*,\s*(\d+(?:\.\d+)?))?\s*\)$""", s, re.I)
    if m:
        px, py, nx, ny = _resolve_point_groups(
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), width, height, regions
        )
        direction = m.group(6).lower()
        notches = float(m.group(7)) if m.group(7) is not None else 5.0
        delta = max(50, min(3000, int(round(notches * 100.0))))
        dx = delta if direction == "right" else (-delta if direction == "left" else 0)
        dy = delta if direction == "up" else (-delta if direction == "down" else 0)
        return ActionResult(frame_id=frame_id, action="scroll", x=px, y=py, norm_x=nx, norm_y=ny, scroll_dx=dx, scroll_dy=dy)
    m = re.match(rf"^scroll\(\s*{_PT_RE}\s*,\s*(-?\d{{1,5}})\s*\)$", s)
    if m:
        px, py, nx, ny = _resolve_point_groups(
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), width, height, regions
        )
        return ActionResult(frame_id=frame_id, action="scroll", x=px, y=py, norm_x=nx, norm_y=ny, scroll_dy=int(m.group(6)))
    m = re.match(r"""^(?:app|open_app)\(\s*["']([^"']+)["']\s*\)$""", s)
    if m:
        return ActionResult(frame_id=frame_id, action="open_app", app=m.group(1).strip())
    m = re.match(r"""^goto\(\s*["']([^"']+)["']\s*\)$""", s)
    if m:
        return ActionResult(frame_id=frame_id, action="goto", url=m.group(1).strip())
    if re.match(r"^(?:back|go_back)\(\s*\)$", s):
        return ActionResult(frame_id=frame_id, action="go_back")
    m = re.match(r"^wait\(\s*(\d+(?:\.\d+)?)?\s*\)$", s)
    if m:
        sec = float(m.group(1)) if m.group(1) is not None else 0.5
        return ActionResult(frame_id=frame_id, action="wait", wait_s=min(max(sec, 0.1), 5.0))
    m = re.match(r'^done\(\s*(?:"((?:\\.|[^"\\])*)")?\s*\)$', s)
    if m:
        res_txt = (m.group(1) or "").replace('\\"', '"').replace("\\n", "\n")
        return ActionResult(frame_id=frame_id, action="terminate", done=True, status="success", result=res_txt)
    m = re.match(r'^fail\(\s*(?:"((?:\\.|[^"\\])*)")?\s*\)$', s)
    if m:
        res_txt = (m.group(1) or "").replace('\\"', '"').replace("\\n", "\n")
        return ActionResult(frame_id=frame_id, action="terminate", done=True, status="failure", result=res_txt)
    return None


def parse_compact_actions(
    text: str,
    width: int,
    height: int,
    frame_id: int,
    regions: list[RegionBox] | tuple[RegionBox, ...] = (),
) -> list[ActionResult]:
    out: list[ActionResult] = []
    for seg in _split_compact_chain(text)[:4]:
        parsed = _parse_single_compact(seg, width, height, frame_id, regions=regions)
        if parsed is not None:
            out.append(parsed)
    if out:
        return out
    m = re.search(
        r"""\b(?:rc|rdbl|rtriple|rrclick|rhover|click|dbl|double_click|triple|triple_click|rclick|right_click|hover|drag|type|key|scroll|app|open_app|goto|back|go_back|wait|done|fail)\([^)\n]*\)""",
        text,
    )
    if m:
        parsed = _parse_single_compact(m.group(0), width, height, frame_id, regions=regions)
        if parsed is not None:
            return [parsed]
    return []


def parse_compact_action(
    text: str,
    width: int,
    height: int,
    frame_id: int,
    regions: list[RegionBox] | tuple[RegionBox, ...] = (),
) -> ActionResult | None:
    actions = parse_compact_actions(text, width, height, frame_id, regions=regions)
    if not actions:
        return None
    base = actions[0]
    if len(actions) > 1 and not base.done:
        extras = [a.to_dict() for a in actions[1:] if not a.done]
        if extras:
            base = replace(base, extra_actions=extras)
    return base


def _format_point(coord: list[Any]) -> str:
    if len(coord) == 3:
        return f"@{int(round(float(coord[0])))}:{int(round(float(coord[1])))},{int(round(float(coord[2])))}"
    return f"{int(round(float(coord[0])))},{int(round(float(coord[1])))}"


def format_compact_call(call_args: dict[str, Any]) -> str:
    act = str(call_args.get("action", "wait"))
    coord = call_args.get("coordinate")
    if act in ("left_click", "double_click", "triple_click", "right_click", "hover", "mouse_move") and isinstance(coord, list) and len(coord) in (2, 3):
        v = {
            "left_click": "click",
            "double_click": "dbl",
            "triple_click": "triple",
            "right_click": "rclick",
            "mouse_move": "hover",
        }.get(act, act)
        return f"{v}({_format_point(coord)})"
    if act == "drag" and isinstance(coord, list) and len(coord) in (2, 3):
        ec = call_args.get("end_coordinate") or call_args.get("to_coordinate") or [0, 0]
        return f"drag({_format_point(coord)},{_format_point(ec)})"
    if act == "type":
        txt = str(call_args.get("text") or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        flags = []
        if _as_bool(call_args.get("replace", False)):
            flags.append("clear=1")
        if _as_bool(call_args.get("submit", False)):
            flags.append("enter=1")
        suffix = ("," + ",".join(flags)) if flags else ""
        return f'type("{txt}"{suffix})'
    if act == "key":
        keys = call_args.get("keys")
        k = "+".join(str(x) for x in keys) if isinstance(keys, list) else str(keys or "")
        return f'key("{k}")'
    if act == "scroll":
        pt = _format_point(coord) if (isinstance(coord, list) and len(coord) in (2, 3)) else "500,500"
        dy = int(round(float(call_args.get("pixels") or 0)))
        direction = "up" if dy > 0 else "down"
        notches = max(1, int(round(abs(dy) / 100.0))) if dy != 0 else 5
        return f'scroll({pt},"{direction}",{notches})'
    if act == "open_app":
        app = str(call_args.get("app") or call_args.get("text") or "").replace('"', '\\"')
        return f'app("{app}")'
    if act == "goto":
        url = str(call_args.get("url") or call_args.get("text") or "").replace('"', '\\"')
        return f'goto("{url}")'
    if act == "go_back":
        return "back()"
    if act == "terminate":
        res = str(call_args.get("result") or call_args.get("text") or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        if str(call_args.get("status", "success")).lower() == "failure":
            return f'fail("{res}")' if res else 'fail("")'
        return f'done("{res}")' if res else "done()"
    return "wait()"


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
    regions: list[RegionBox] | tuple[RegionBox, ...] = (),
) -> ActionResult:
    act = str(args.get("action", "wait"))
    if act == "mouse_move":
        act = "hover"
    coord = args.get("coordinate")
    raw_reg = args.get("region")
    explicit_reg: int | None = None
    if raw_reg is not None:
        try:
            explicit_reg = int(raw_reg)
        except Exception:
            explicit_reg = None
    px_x, px_y, nx, ny = 0, 0, 0, 0
    has_coord = isinstance(coord, list) and len(coord) in (2, 3)
    if has_coord:
        px_x, px_y, nx, ny, _ = resolve_region_coordinate(coord, regions, width, height, explicit_region=explicit_reg)
    end_coord = args.get("end_coordinate") or args.get("to_coordinate")
    ex, ey, enx, eny = 0, 0, 0, 0
    if isinstance(end_coord, list) and len(end_coord) in (2, 3):
        ex, ey, enx, eny, _ = resolve_region_coordinate(end_coord, regions, width, height, explicit_region=explicit_reg)
    if act == "type" and has_coord:
        act = "type_at"
    text = str(args.get("text") or "").replace("\\n", "\n")
    replace_flag = _as_bool(args.get("replace", False))
    submit_flag = _as_bool(args.get("submit", False))
    app_name = str(args.get("app") or (text if act == "open_app" else "")).strip()
    url_val = str(args.get("url") or (text if act == "goto" else "")).strip()
    keys = args.get("keys")
    key = "+".join(str(k) for k in keys) if isinstance(keys, list) else str(keys or "")
    scroll_dy = int(round(float(args.get("pixels") or 0)))
    done = act == "terminate"
    status = str(args.get("status") or ("success" if done else ""))
    result_text = str(args.get("result") or (text if done else "")).strip()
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
        url=url_val,
        key=key,
        scroll_dy=scroll_dy,
        done=done,
        status=status,
        result=result_text,
    )


def build_rollover_summary(sess: _VLLMSession) -> str:
    bits = [f"Context rolled over cleanly at step {sess.step_count}."]
    if sess.recent_actions:
        bits.append(f"Recent actions: {' -> '.join(sess.recent_actions[-6:])}.")
    if sess.s2_plan_tail:
        bits.append(f"Prior plan: {sess.s2_plan_tail}")
    bits.append("Re-verify current state from this screen and continue the task.")
    return " ".join(bits)


def split_think_and_content(raw_text: str, *, expect_think: bool = False) -> tuple[str, str]:
    if "</think>" in raw_text:
        head, tail = raw_text.split("</think>", 1)
        head = head.split("<think>", 1)[-1]
        return head.strip(), tail.strip()
    if "<think>" in raw_text:
        return raw_text.split("<think>", 1)[-1].strip(), ""
    if expect_think:
        return raw_text.strip(), ""
    return "", raw_text.strip()


def effective_repeat_streak(sess: _VLLMSession, revisits: int, step_stagnant: bool) -> int:
    if sess.repeat_streak >= 2 and (step_stagnant or revisits >= 1):
        return sess.repeat_streak
    return 0


def select_escalation_reason(
    sess: _VLLMSession,
    revisits: int,
    step_changed: float,
    force_thinking: bool,
    entropy_threshold: float,
    dual_model: bool,
    rollover_due: bool,
    repeat_streak: int | None = None,
) -> str:
    cfg = sess.config
    if cfg.stateless_single_frame:
        return ""
    if rollover_due:
        return "context_rollover"
    if sess.pending_error:
        return "parse_recovery"
    eff_repeat = sess.repeat_streak if repeat_streak is None else repeat_streak
    if eff_repeat >= 2:
        return f"action_repeat:{eff_repeat}"
    if revisits >= 2:
        return f"state_revisit:{revisits}"
    if sess.last_entropy >= entropy_threshold:
        return f"high_entropy:{sess.last_entropy:.2f}"
    if force_thinking or (dual_model and sess.step_count > 0 and step_changed >= 0.45):
        return "transition"
    if sess.step_count == 0 and (cfg.os_hint == "macos" or dual_model):
        return "initial_plan"
    return ""


def build_stateful_prompt_text(
    sess: _VLLMSession,
    env_prefix: str,
    revisits: int,
    compact: bool,
    rollover_summary: str = "",
    repeat_streak: int | None = None,
) -> str:
    cfg = sess.config
    eff_repeat = sess.repeat_streak if repeat_streak is None else repeat_streak
    if rollover_summary:
        prompt_text = f"{env_prefix}Task: {cfg.instruction}\n{rollover_summary}"
    elif sess.step_count == 0:
        prompt_text = f"{env_prefix}Task: {cfg.instruction}"
    elif eff_repeat >= 2:
        alt_hint = (
            " (for example open_app to switch/launch apps, or a different control)"
            if cfg.os_hint == "macos"
            else " (click a different control, scroll, or use a keyboard shortcut)"
        )
        prompt_text = (
            f"{env_prefix}Action loop detected: you already ran {sess.last_action_summary} "
            f"{eff_repeat} times in a row without advancing the task. "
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
    return prompt_text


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
    if res.action == "goto":
        return f"goto({res.url[:48]!r})"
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
    if res.action == "goto":
        return ("goto", res.url.lower())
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
    images: list[Image.Image] = field(default_factory=list)
    image_uuids: list[str] = field(default_factory=list)
    state_tracker: VisualStateTracker = field(default_factory=VisualStateTracker)
    step_count: int = 0
    last_prompt_tokens: int = 0
    rollover_count: int = 0
    last_entropy: float = 0.0
    pending_error: str = ""
    recent_actions: list[str] = field(default_factory=list)
    s2_plan_tail: str = ""
    last_action_sig: tuple[Any, ...] | None = None
    last_action_summary: str = ""
    repeat_streak: int = 0
    last_rgb: np.ndarray | None = None
    pframe_streak: int = 0


def commit_and_build_action(
    sess: _VLLMSession,
    frame_id: int,
    compact: bool,
    use_xml_jump: bool,
    use_thinking: bool,
    use_s1_model: bool,
    rollover_due: bool,
    env_prefix: str,
    pending_user_msg: dict[str, Any] | None,
    pending_image: Image.Image | None,
    content: str,
    reasoning: str,
    tool_accum: dict[int, dict[str, Any]],
    telemetry: dict[str, Any],
    dict_tool_args: bool = False,
    pending_images: list[Image.Image] | None = None,
    pending_image_uuids: list[str] | None = None,
    active_regions: list[RegionBox] | tuple[RegionBox, ...] = (),
) -> ActionResult:
    cfg = sess.config
    if use_thinking and reasoning:
        sess.s2_plan_tail = extract_plan_tail(reasoning)
    sess.last_prompt_tokens = int(telemetry.get("prompt_tokens", 0))

    if compact:
        parsed_compact = parse_compact_action(content, cfg.width, cfg.height, frame_id, regions=active_regions)
        if not cfg.stateless_single_frame:
            if parsed_compact is not None:
                if rollover_due:
                    sess.messages = [{"role": "system", "content": sess.sys_prompt}]
                    sess.images = []
                    sess.image_uuids = []
                    sess.rollover_count += 1
                sess.messages.append(
                    pending_user_msg
                    if pending_user_msg is not None
                    else {"role": "user", "content": f"{env_prefix}[S1 observation]"}
                )
                if pending_images:
                    sess.images.extend(pending_images)
                    if pending_image_uuids:
                        sess.image_uuids.extend(pending_image_uuids)
                elif pending_image is not None:
                    sess.images.append(pending_image)
                    if pending_image_uuids:
                        sess.image_uuids.extend(pending_image_uuids)
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    assistant_msg["reasoning_content"] = reasoning
                sess.messages.append(assistant_msg)
                sig = action_signature(parsed_compact)
                if not parsed_compact.extra_actions and sig == sess.last_action_sig and parsed_compact.action != "scroll":
                    sess.repeat_streak += 1
                else:
                    sess.last_action_sig = sig
                    sess.repeat_streak = 1
                summary = format_action_summary(parsed_compact)
                sess.last_action_summary = summary
                sess.recent_actions.append(summary)
                sess.recent_actions = sess.recent_actions[-6:]
                sess.step_count += 1
            else:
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
        action_objs = [
            parse_action_args(c_args, cfg.width, cfg.height, frame_id, regions=active_regions)
            for _, c_args in parsed_calls
        ]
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
            if rollover_due:
                sess.messages = [{"role": "system", "content": sess.sys_prompt}]
                sess.images = []
                sess.image_uuids = []
                sess.rollover_count += 1
            sess.messages.append(
                pending_user_msg
                if pending_user_msg is not None
                else {"role": "user", "content": f"{env_prefix}[S1 observation]"}
            )
            if pending_images:
                sess.images.extend(pending_images)
                if pending_image_uuids:
                    sess.image_uuids.extend(pending_image_uuids)
            elif pending_image is not None:
                sess.images.append(pending_image)
                if pending_image_uuids:
                    sess.image_uuids.extend(pending_image_uuids)
            assistant_msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": (c_args if dict_tool_args else json.dumps(c_args, separators=(",", ":"))),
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
                format_action_summary(parse_action_args(c_args, cfg.width, cfg.height, frame_id, regions=active_regions))
                for _, c_args in parsed_calls
            )
            sess.last_action_summary = chain_summary
            sess.recent_actions.append(chain_summary)
            sess.recent_actions = sess.recent_actions[-6:]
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
            sess.pending_error = (
                f"Previous response failed ({raw_error or 'missing tool call'}). "
                "Keep reasoning brief and emit one valid computer_use tool call."
            )

    if parsed_calls or cfg.stateless_single_frame:
        sess.step_count += 1
    return replace(base, raw_output=raw_tool_str or content, **telemetry)


def token_entropy_stats(logprob_items: list[dict[str, Any]]) -> tuple[float, float]:
    entropies: list[float] = []
    top1_probs: list[float] = []
    in_quotes = False
    for item in logprob_items:
        tok = str(item.get("token", ""))
        stripped = tok.strip()
        if '"' in tok:
            for ch in tok:
                if ch == '"':
                    in_quotes = not in_quotes
            continue
        if in_quotes:
            continue
        if not stripped or all(ch in "0123456789,()@:;.-+[]{} \t\r\n" for ch in stripped):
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
        reasoning_effort: str = "low",
        jpeg_quality: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.s1_base_url = s1_base_url.rstrip("/") if s1_base_url else None
        self.s1_model = s1_model or None
        self._dual_model = bool(self.s1_base_url and self.s1_model)
        self.s1_entropy_threshold = s1_entropy_threshold
        self.reasoning_effort = reasoning_effort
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
        revisits, step_changed, obs_grid = sess.state_tracker.peek(canvas_rgb, env_state=env_state)
        step_stagnant = sess.state_tracker.is_stagnant(obs_grid)
        eff_repeat = effective_repeat_streak(sess, revisits, step_stagnant)

        rollover_due = (
            not cfg.stateless_single_frame
            and not self._dual_model
            and cfg.rollover_token_limit > 0
            and sess.last_prompt_tokens >= cfg.rollover_token_limit
        )
        escalation_reason = select_escalation_reason(
            sess=sess,
            revisits=revisits,
            step_changed=step_changed,
            force_thinking=force_thinking,
            entropy_threshold=self.s1_entropy_threshold,
            dual_model=self._dual_model,
            rollover_due=rollover_due,
            repeat_streak=eff_repeat,
        )

        use_thinking = cfg.thinking or bool(escalation_reason)
        use_s1_model = self._dual_model and (not use_thinking)
        active_client = self._s1_client if (use_s1_model and self._s1_client is not None) else self._client
        active_model = self.s1_model if (use_s1_model and self.s1_model) else self.model
        img_url = await asyncio.to_thread(encode_jpeg_data_url, canvas_rgb, self.jpeg_quality)

        env_prefix = f"[{env_state.strip()}]\n" if env_state.strip() else ""
        pending_user_msg: dict[str, Any] | None = None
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
            rollover_summary = build_rollover_summary(sess) if rollover_due else ""
            prompt_text = build_stateful_prompt_text(
                sess,
                env_prefix,
                revisits,
                compact,
                rollover_summary,
                repeat_streak=eff_repeat,
            )
            pending_user_msg = {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": prompt_text},
                ],
            }
            base_history = [{"role": "system", "content": sess.sys_prompt}] if rollover_due else sess.messages
            request_messages = [*base_history, pending_user_msg]

        model_lc = active_model.lower()
        is_qwen = "qwen" in model_lc
        use_xml_jump = is_qwen and (not compact) and (not use_thinking)
        payload_messages = (
            [*request_messages, {"role": "assistant", "content": XML_TOOL_PREFILL}]
            if use_xml_jump
            else request_messages
        )
        stuck_level = max(revisits, eff_repeat)
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": payload_messages,
            "max_tokens": cfg.max_tokens_think if use_thinking else (32 if compact else cfg.max_tokens_act),
            "temperature": 0.4 if stuck_level >= 2 else 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not cfg.stateless_single_frame:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5
        if is_qwen:
            ct_kwargs: dict[str, Any] = {
                "enable_thinking": (use_thinking if compact else True),
                "preserve_thinking": True,
            }
            if not compact and self.reasoning_effort:
                ct_kwargs["reasoning_effort"] = self.reasoning_effort
            payload["chat_template_kwargs"] = ct_kwargs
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
        sess.state_tracker.commit(obs_grid, step_changed)
        if not cfg.stateless_single_frame and not use_s1_model:
            sess.pending_error = ""
        ttft_ms = ((first_tok_at - req_t0) * 1000.0) if first_tok_at is not None else ((t_end - req_t0) * 1000.0)
        decode_ms = max(0.0, (t_end - req_t0) * 1000.0 - ttft_ms)
        server_ms = (t_end - t_start) * 1000.0

        action_entropy, min_top1_prob = token_entropy_stats(logprob_items)
        sess.last_entropy = 0.0 if use_thinking else action_entropy

        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts).strip()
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
        return commit_and_build_action(
            sess=sess,
            frame_id=frame_id,
            compact=compact,
            use_xml_jump=use_xml_jump,
            use_thinking=use_thinking,
            use_s1_model=use_s1_model,
            rollover_due=rollover_due,
            env_prefix=env_prefix,
            pending_user_msg=pending_user_msg,
            pending_image=None,
            content=content,
            reasoning=reasoning,
            tool_accum=tool_accum,
            telemetry=telemetry,
            dict_tool_args=False,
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
