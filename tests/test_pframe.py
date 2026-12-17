import numpy as np

from pineapple.pframe import (
    build_pframe_regions,
    encode_global_to_region_coord,
    resolve_region_coordinate,
    should_send_pframe,
)


def test_multiregion_clustering_and_roundtrip_mapping() -> None:
    base = np.full((720, 1280, 3), 245, dtype=np.uint8)
    cur = base.copy()
    # Two opposite-corner dirty regions: top-left modal + bottom-right toast
    cur[96:192, 128:288] = (220, 40, 40)
    cur[576:640, 960:1152] = (30, 90, 220)

    regions, area_ratio = build_pframe_regions(base, cur, tile_size=32, halo=1, merge_gap=2, max_regions=3)
    assert len(regions) == 2
    assert area_ratio < 0.15
    assert regions[0].region_id == 1 and regions[1].region_id == 2
    assert regions[0].tag().startswith("R1[") and regions[1].tag().startswith("R2[")
    assert regions[0].tag(include_bounds=False) == "Region @1:"

    # Centered min_crop_px expansion keeps small dirty targets centered inside >=384x384 context
    small_cur = base.copy()
    small_cur[340:380, 620:660] = (10, 10, 200)
    padded, _ = build_pframe_regions(base, small_cur, min_crop_px=384)
    assert len(padded) == 1
    assert (padded[0].x1 - padded[0].x0) >= 384 and (padded[0].y1 - padded[0].y0) >= 384
    assert padded[0].contains_px(640, 360)
    up = padded[0].crop_from(small_cur, upscale=2.0)
    assert up.width == (padded[0].x1 - padded[0].x0) * 2

    # Roundtrip target inside Region 1
    enc1 = encode_global_to_region_coord(208, 144, regions, 1280, 720)
    assert len(enc1) == 3 and enc1[0] == 1
    px_x, px_y, _, _, reg = resolve_region_coordinate(enc1, regions, 1280, 720)
    assert reg == 1 and abs(px_x - 208) <= 1 and abs(px_y - 144) <= 1

    # Roundtrip target inside Region 2
    enc2 = encode_global_to_region_coord(1056, 608, regions, 1280, 720)
    assert len(enc2) == 3 and enc2[0] == 2
    px_x2, px_y2, _, _, reg2 = resolve_region_coordinate(enc2, regions, 1280, 720)
    assert reg2 == 2 and abs(px_x2 - 1056) <= 1 and abs(px_y2 - 608) <= 1

    # Target outside all regions -> global [x, y] on Turn-0 I-frame (region=0)
    enc0 = encode_global_to_region_coord(640, 360, regions, 1280, 720)
    assert len(enc0) == 2
    px_x0, px_y0, _, _, reg0 = resolve_region_coordinate(enc0, regions, 1280, 720)
    assert reg0 == 0 and abs(px_x0 - 640) <= 1 and abs(px_y0 - 360) <= 1


def test_should_send_pframe_contract() -> None:
    base = np.full((720, 1280, 3), 245, dtype=np.uint8)
    cur = base.copy()
    cur[100:160, 200:320] = 20
    regions, ratio = build_pframe_regions(base, cur)

    assert should_send_pframe(step_count=1, use_thinking=False, regions=regions, area_ratio=ratio, pframe_streak=0)
    assert not should_send_pframe(step_count=0, use_thinking=False, regions=regions, area_ratio=ratio, pframe_streak=0)
    assert not should_send_pframe(step_count=2, use_thinking=True, regions=regions, area_ratio=ratio, pframe_streak=1)
    assert not should_send_pframe(step_count=2, use_thinking=False, regions=regions, area_ratio=0.40, pframe_streak=1)
    assert not should_send_pframe(step_count=8, use_thinking=False, regions=regions, area_ratio=ratio, pframe_streak=7)
