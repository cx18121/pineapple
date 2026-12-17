from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import struct
from typing import Any
import zlib

import numpy as np
from PIL import Image


MAGIC = b"PNAP"
VERSION = 1

MSG_OPEN = 1
MSG_TILE_DELTA = 2
MSG_FULL_FRAME = 3
MSG_ACTION = 4
MSG_INTERRUPT = 5
MSG_READY = 6
MSG_ENV_STATE = 7

HEADER_STRUCT = struct.Struct("!4sBB")
TILE_DELTA_STRUCT = struct.Struct("!IHBB")
FULL_FRAME_STRUCT = struct.Struct("!IB")


@dataclass(frozen=True)
class TileDeltaPacket:
    frame_id: int
    tile_size: int
    force_thinking: bool
    coords: list[tuple[int, int]]
    tiles_rgb: np.ndarray


@dataclass(frozen=True)
class FullFramePacket:
    frame_id: int
    force_thinking: bool
    jpeg_bytes: bytes


def pack_json_msg(msg_type: int, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return HEADER_STRUCT.pack(MAGIC, VERSION, msg_type) + body


def unpack_msg(data: bytes) -> tuple[int, Any]:
    if len(data) < HEADER_STRUCT.size:
        raise ValueError(f"Packet too short: {len(data)}")
    magic, ver, msg_type = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Invalid header magic={magic!r} ver={ver}")
    body = data[HEADER_STRUCT.size:]
    if msg_type in (MSG_OPEN, MSG_ACTION, MSG_READY, MSG_ENV_STATE):
        return msg_type, json.loads(body.decode("utf-8"))
    if msg_type == MSG_INTERRUPT:
        return msg_type, {}
    if msg_type == MSG_FULL_FRAME:
        frame_id, force_think = FULL_FRAME_STRUCT.unpack_from(body, 0)
        return msg_type, FullFramePacket(
            frame_id=frame_id,
            force_thinking=bool(force_think),
            jpeg_bytes=body[FULL_FRAME_STRUCT.size:],
        )
    if msg_type == MSG_TILE_DELTA:
        frame_id, num_tiles, tile_size, force_think = TILE_DELTA_STRUCT.unpack_from(body, 0)
        raw = zlib.decompress(body[TILE_DELTA_STRUCT.size:])
        coord_bytes = num_tiles * 4
        coords = [struct.unpack_from("!HH", raw, i * 4) for i in range(num_tiles)]
        tiles = np.frombuffer(raw, dtype=np.uint8, offset=coord_bytes).reshape(
            num_tiles, tile_size, tile_size, 3
        ).copy()
        return msg_type, TileDeltaPacket(
            frame_id=frame_id,
            tile_size=tile_size,
            force_thinking=bool(force_think),
            coords=coords,
            tiles_rgb=tiles,
        )
    raise ValueError(f"Unknown message type: {msg_type}")


def pad_to_tile(rgb: np.ndarray, tile_size: int) -> np.ndarray:
    h, w, _ = rgb.shape
    pad_h = (tile_size - (h % tile_size)) % tile_size
    pad_w = (tile_size - (w % tile_size)) % tile_size
    if pad_h == 0 and pad_w == 0:
        return rgb
    return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def compute_dirty_tiles(
    prev_rgb: np.ndarray | None,
    curr_rgb: np.ndarray,
    tile_size: int = 32,
    mean_threshold: float = 1.5,
) -> tuple[list[tuple[int, int]], np.ndarray, float]:
    curr_pad = pad_to_tile(curr_rgb, tile_size)
    gh = curr_pad.shape[0] // tile_size
    gw = curr_pad.shape[1] // tile_size
    total = gh * gw
    blocks = curr_pad.reshape(gh, tile_size, gw, tile_size, 3).transpose(0, 2, 1, 3, 4)

    if prev_rgb is None:
        coords = [(ty, tx) for ty in range(gh) for tx in range(gw)]
        return coords, blocks.reshape(total, tile_size, tile_size, 3).copy(), 1.0

    prev_pad = pad_to_tile(prev_rgb, tile_size)
    diff = np.abs(curr_pad.astype(np.int16) - prev_pad.astype(np.int16))
    diff_blocks = diff.reshape(gh, tile_size, gw, tile_size, 3)
    if mean_threshold <= 0.0:
        dirty_mask = diff_blocks.any(axis=(1, 3, 4))
    else:
        dirty_mask = diff_blocks.mean(axis=(1, 3, 4)) >= mean_threshold
    ys, xs = np.nonzero(dirty_mask)
    if len(ys) == 0:
        return [], np.empty((0, tile_size, tile_size, 3), dtype=np.uint8), 0.0
    coords = [(int(y), int(x)) for y, x in zip(ys, xs)]
    tiles = np.ascontiguousarray(blocks[ys, xs])
    return coords, tiles, float(len(ys) / total)


def pack_tile_delta(
    frame_id: int,
    coords: list[tuple[int, int]],
    tiles_rgb: np.ndarray,
    tile_size: int = 32,
    force_thinking: bool = False,
) -> bytes:
    coord_buf = bytearray(len(coords) * 4)
    for idx, (ty, tx) in enumerate(coords):
        struct.pack_into("!HH", coord_buf, idx * 4, ty, tx)
    compressed = zlib.compress(bytes(coord_buf) + tiles_rgb.tobytes(), level=1)
    header = HEADER_STRUCT.pack(MAGIC, VERSION, MSG_TILE_DELTA)
    meta = TILE_DELTA_STRUCT.pack(frame_id, len(coords), tile_size, int(force_thinking))
    return header + meta + compressed


def pack_full_frame(
    frame_id: int,
    rgb: np.ndarray,
    jpeg_quality: int = 90,
    force_thinking: bool = False,
) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=jpeg_quality)
    header = HEADER_STRUCT.pack(MAGIC, VERSION, MSG_FULL_FRAME)
    meta = FULL_FRAME_STRUCT.pack(frame_id, int(force_thinking))
    return header + meta + buf.getvalue()


def pack_frame(
    frame_id: int,
    is_initial: bool,
    rgb: np.ndarray,
    coords: list[tuple[int, int]],
    tiles_rgb: np.ndarray,
    dirty_ratio: float,
    tile_size: int = 32,
    force_thinking: bool = False,
    full_frame_threshold: float = 0.35,
) -> tuple[bytes, str]:
    if is_initial or dirty_ratio >= full_frame_threshold:
        return pack_full_frame(frame_id, rgb, force_thinking=force_thinking), "full_jpeg"
    return (
        pack_tile_delta(frame_id, coords, tiles_rgb, tile_size=tile_size, force_thinking=force_thinking),
        "tile_delta",
    )


def apply_tile_delta(canvas_rgb: np.ndarray, packet: TileDeltaPacket) -> np.ndarray:
    h, w, _ = canvas_rgb.shape
    ts = packet.tile_size
    for idx, (ty, tx) in enumerate(packet.coords):
        y0 = ty * ts
        x0 = tx * ts
        y1 = min(y0 + ts, h)
        x1 = min(x0 + ts, w)
        canvas_rgb[y0:y1, x0:x1] = packet.tiles_rgb[idx, : y1 - y0, : x1 - x0]
    return canvas_rgb


def tile_luma_grid(rgb: np.ndarray, tile_size: int = 32) -> np.ndarray:
    h, w, _ = rgb.shape
    ch, cw = (h // tile_size) * tile_size, (w // tile_size) * tile_size
    luma = 0.299 * rgb[:ch, :cw, 0] + 0.587 * rgb[:ch, :cw, 1] + 0.114 * rgb[:ch, :cw, 2]
    return luma.reshape(ch // tile_size, tile_size, cw // tile_size, tile_size).mean(axis=(1, 3)).astype(np.float32)


class VisualStateTracker:
    def __init__(
        self,
        tile_size: int = 16,
        tile_delta_threshold: float = 6.0,
        max_changed_frac: float = 0.002,
        max_peak_delta: float = 15.0,
        window: int = 16,
    ) -> None:
        self.tile_size = tile_size
        self.tile_delta_threshold = tile_delta_threshold
        self.max_changed_frac = max_changed_frac
        self.max_peak_delta = max_peak_delta
        self.window = window
        self.history: list[tuple[np.ndarray, str]] = []
        self.last_step_changed_frac: float = 1.0

    @staticmethod
    def _norm_env(env_state: str) -> str:
        return " ".join(env_state.strip().split())

    def _same_state(self, a: tuple[np.ndarray, str], b: tuple[np.ndarray, str]) -> bool:
        grid_a, env_a = a
        grid_b, env_b = b
        if (env_a or env_b) and env_a != env_b:
            return False
        if grid_a.shape != grid_b.shape:
            return False
        diff = np.abs(grid_a - grid_b)
        changed_frac = float((diff >= self.tile_delta_threshold).mean())
        return changed_frac <= self.max_changed_frac and float(diff.max()) < self.max_peak_delta

    def peek(self, rgb: np.ndarray, env_state: str = "") -> tuple[int, float, tuple[np.ndarray, str]]:
        grid = tile_luma_grid(rgb, tile_size=self.tile_size)
        obs = (grid, self._norm_env(env_state))
        if self.history and self.history[-1][0].shape == grid.shape:
            step_changed = float((np.abs(grid - self.history[-1][0]) >= self.tile_delta_threshold).mean())
        else:
            step_changed = 1.0
        revisits = sum(1 for prev in self.history[-self.window:] if self._same_state(obs, prev))
        return revisits, step_changed, obs

    def is_stagnant(self, obs: tuple[np.ndarray, str]) -> bool:
        return bool(self.history) and self._same_state(obs, self.history[-1])

    def commit(self, obs: tuple[np.ndarray, str], step_changed: float) -> None:
        self.last_step_changed_frac = step_changed
        self.history.append(obs)

    def observe(self, rgb: np.ndarray, env_state: str = "") -> int:
        revisits, step_changed, obs = self.peek(rgb, env_state=env_state)
        self.commit(obs, step_changed)
        return revisits


def decode_full_frame(packet: FullFramePacket) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(packet.jpeg_bytes)).convert("RGB")).copy()
