from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from PIL import Image

from pineapple.protocol import compute_dirty_tiles


@dataclass(frozen=True, slots=True)
class RegionBox:
    region_id: int
    x0: int
    y0: int
    x1: int
    y1: int
    nx0: int
    ny0: int
    nx1: int
    ny1: int

    def crop_from(self, rgb: np.ndarray, upscale: float = 1.0) -> Image.Image:
        img = Image.fromarray(rgb[self.y0 : self.y1, self.x0 : self.x1])
        if upscale > 1.01:
            nw = max(1, int(round(img.width * upscale)))
            nh = max(1, int(round(img.height * upscale)))
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
        return img

    def tag(self, include_bounds: bool = True) -> str:
        if include_bounds:
            return f"R{self.region_id}[{self.nx0},{self.ny0},{self.nx1},{self.ny1}]:"
        return f"Region @{self.region_id}:"

    def contains_px(self, px_x: int, px_y: int) -> bool:
        return self.x0 <= px_x <= self.x1 and self.y0 <= px_y <= self.y1


def cluster_dirty_coords(
    dirty_coords: Sequence[tuple[int, int]],
    width: int,
    height: int,
    *,
    tile_size: int = 32,
    halo: int = 1,
    merge_gap: int = 2,
    max_regions: int = 3,
    min_crop_px: int = 64,
) -> list[RegionBox]:
    if not dirty_coords:
        return []
    tiles_w = math.ceil(width / tile_size)
    tiles_h = math.ceil(height / tile_size)
    dirty_set = {(ty, tx) for ty, tx in dirty_coords if 0 <= ty < tiles_h and 0 <= tx < tiles_w}
    visited: set[tuple[int, int]] = set()
    boxes: list[list[int]] = []

    for seed in sorted(dirty_set):
        if seed in visited:
            continue
        q = deque([seed])
        visited.add(seed)
        min_ty = max_ty = seed[0]
        min_tx = max_tx = seed[1]
        while q:
            cy, cx = q.popleft()
            min_ty = min(min_ty, cy)
            max_ty = max(max_ty, cy)
            min_tx = min(min_tx, cx)
            max_tx = max(max_tx, cx)
            for dy in range(-merge_gap, merge_gap + 1):
                for dx in range(-merge_gap, merge_gap + 1):
                    nb = (cy + dy, cx + dx)
                    if nb in dirty_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        boxes.append([
            max(0, min_tx - halo),
            max(0, min_ty - halo),
            min(tiles_w, max_tx + halo + 1),
            min(tiles_h, max_ty + halo + 1),
        ])

    changed = True
    while changed:
        changed = False
        merged_out: list[list[int]] = []
        for b in boxes:
            did_merge = False
            for o in merged_out:
                if not (b[2] < o[0] or o[2] < b[0] or b[3] < o[1] or o[3] < b[1]):
                    o[0] = min(o[0], b[0])
                    o[1] = min(o[1], b[1])
                    o[2] = max(o[2], b[2])
                    o[3] = max(o[3], b[3])
                    did_merge = True
                    changed = True
                    break
            if not did_merge:
                merged_out.append(b)
        boxes = merged_out

    while len(boxes) > max_regions:
        best_pair = (0, 1)
        best_area = 10**9
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ux0 = min(boxes[i][0], boxes[j][0])
                uy0 = min(boxes[i][1], boxes[j][1])
                ux1 = max(boxes[i][2], boxes[j][2])
                uy1 = max(boxes[i][3], boxes[j][3])
                area = (ux1 - ux0) * (uy1 - uy0)
                if area < best_area:
                    best_area = area
                    best_pair = (i, j)
        i, j = best_pair
        merged_box = [
            min(boxes[i][0], boxes[j][0]),
            min(boxes[i][1], boxes[j][1]),
            max(boxes[i][2], boxes[j][2]),
            max(boxes[i][3], boxes[j][3]),
        ]
        boxes = [boxes[k] for k in range(len(boxes)) if k not in (i, j)] + [merged_box]

    boxes.sort(key=lambda b: (b[1], b[0]))
    regions: list[RegionBox] = []
    for idx, (tx0, ty0, tx1, ty1) in enumerate(boxes, start=1):
        x0 = tx0 * tile_size
        y0 = ty0 * tile_size
        x1 = min(width, tx1 * tile_size)
        y1 = min(height, ty1 * tile_size)
        if x1 - x0 < min_crop_px:
            pad_x = min_crop_px - (x1 - x0)
            x0 = max(0, x0 - pad_x // 2)
            x1 = min(width, x0 + min_crop_px)
            x0 = max(0, x1 - min_crop_px)
        if y1 - y0 < min_crop_px:
            pad_y = min_crop_px - (y1 - y0)
            y0 = max(0, y0 - pad_y // 2)
            y1 = min(height, y0 + min_crop_px)
            y0 = max(0, y1 - min_crop_px)
        regions.append(
            RegionBox(
                region_id=idx,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                nx0=int(round(x0 * 1000.0 / width)),
                ny0=int(round(y0 * 1000.0 / height)),
                nx1=int(round(x1 * 1000.0 / width)),
                ny1=int(round(y1 * 1000.0 / height)),
            )
        )
    return regions


def build_pframe_regions(
    prev_rgb: np.ndarray | None,
    cur_rgb: np.ndarray,
    *,
    tile_size: int = 32,
    halo: int = 1,
    merge_gap: int = 2,
    max_regions: int = 3,
    min_crop_px: int = 64,
) -> tuple[list[RegionBox], float]:
    h, w, _ = cur_rgb.shape
    if prev_rgb is None or prev_rgb.shape != cur_rgb.shape:
        return [], 1.0
    coords, _, dirty_ratio = compute_dirty_tiles(prev_rgb, cur_rgb, tile_size=tile_size)
    if not coords:
        return [], 0.0
    regions = cluster_dirty_coords(
        coords,
        w,
        h,
        tile_size=tile_size,
        halo=halo,
        merge_gap=merge_gap,
        max_regions=max_regions,
        min_crop_px=min_crop_px,
    )
    # Effective area ratio of the expanded crops relative to full frame
    crop_area = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in regions)
    area_ratio = float(crop_area) / float(max(1, w * h))
    return regions, max(float(dirty_ratio), area_ratio)


def should_send_pframe(
    *,
    step_count: int,
    use_thinking: bool,
    regions: Sequence[RegionBox],
    area_ratio: float,
    pframe_streak: int,
    max_area_ratio: float = 0.35,
    max_gop: int = 7,
) -> bool:
    if step_count <= 0 or use_thinking:
        return False
    if not regions:
        return False
    if area_ratio >= max_area_ratio:
        return False
    if pframe_streak >= max_gop:
        return False
    return True


def encode_global_to_region_coord(
    px_x: int,
    px_y: int,
    regions: Sequence[RegionBox],
    width: int,
    height: int,
) -> list[int]:
    for r in regions:
        if r.contains_px(px_x, px_y):
            lx = max(0, min(1000, int(round((px_x - r.x0) * 1000.0 / max(1, r.x1 - r.x0)))))
            ly = max(0, min(1000, int(round((px_y - r.y0) * 1000.0 / max(1, r.y1 - r.y0)))))
            return [r.region_id, lx, ly]
    gx = max(0, min(1000, int(round(px_x * 1000.0 / max(1, width)))))
    gy = max(0, min(1000, int(round(px_y * 1000.0 / max(1, height)))))
    return [gx, gy]


def resolve_region_coordinate(
    coord: Sequence[float | int],
    regions: Sequence[RegionBox],
    width: int,
    height: int,
    explicit_region: int | None = None,
) -> tuple[int, int, int, int, int]:
    if len(coord) >= 3:
        reg_id = int(coord[0])
        lx = max(0.0, min(1000.0, float(coord[1])))
        ly = max(0.0, min(1000.0, float(coord[2])))
    elif len(coord) >= 2:
        reg_id = int(explicit_region) if explicit_region is not None else 0
        lx = max(0.0, min(1000.0, float(coord[0])))
        ly = max(0.0, min(1000.0, float(coord[1])))
    else:
        return 0, 0, 0, 0, 0

    if 1 <= reg_id <= len(regions):
        r = regions[reg_id - 1]
        px_x = max(0, min(width - 1, int(round(r.x0 + (lx / 1000.0) * (r.x1 - r.x0)))))
        px_y = max(0, min(height - 1, int(round(r.y0 + (ly / 1000.0) * (r.y1 - r.y0)))))
        nx = max(0, min(1000, int(round(px_x * 1000.0 / max(1, width)))))
        ny = max(0, min(1000, int(round(px_y * 1000.0 / max(1, height)))))
        return px_x, px_y, nx, ny, reg_id

    px_x = max(0, min(width - 1, int(round(lx / 1000.0 * width))))
    px_y = max(0, min(height - 1, int(round(ly / 1000.0 * height))))
    return px_x, px_y, int(round(lx)), int(round(ly)), 0
