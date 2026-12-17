import numpy as np

from pineapple.protocol import (
    MSG_FULL_FRAME,
    MSG_TILE_DELTA,
    VisualStateTracker,
    apply_tile_delta,
    compute_dirty_tiles,
    decode_full_frame,
    pack_frame,
    unpack_msg,
)


def test_tile_delta_roundtrip() -> None:
    f0 = np.full((64, 96, 3), 240, dtype=np.uint8)
    f1 = f0.copy()
    f1[0:32, 32:64] = (220, 40, 40)

    coords0, tiles0, ratio0 = compute_dirty_tiles(None, f0, tile_size=32)
    pkt0, kind0 = pack_frame(0, True, f0, coords0, tiles0, ratio0, tile_size=32)
    assert kind0 == "full_jpeg"
    t0, parsed0 = unpack_msg(pkt0)
    assert t0 == MSG_FULL_FRAME
    canvas = decode_full_frame(parsed0)

    coords1, tiles1, ratio1 = compute_dirty_tiles(f0, f1, tile_size=32)
    assert coords1 == [(0, 1)]
    pkt1, kind1 = pack_frame(1, False, f1, coords1, tiles1, ratio1, tile_size=32)
    assert kind1 == "tile_delta"
    t1, parsed1 = unpack_msg(pkt1)
    assert t1 == MSG_TILE_DELTA
    apply_tile_delta(canvas, parsed1)
    assert np.array_equal(canvas[0:32, 32:64], f1[0:32, 32:64])


def test_visual_state_tracker_peek_commit() -> None:
    tracker = VisualStateTracker()
    f0 = np.zeros((64, 64, 3), dtype=np.uint8)
    f1 = np.full((64, 64, 3), 200, dtype=np.uint8)

    rev0, ch0, grid0 = tracker.peek(f0)
    assert rev0 == 0 and ch0 == 1.0 and len(tracker.history) == 0
    tracker.commit(grid0, ch0)
    assert len(tracker.history) == 1

    rev_dup, ch_dup, _ = tracker.peek(f0)
    assert rev_dup == 1 and ch_dup == 0.0 and len(tracker.history) == 1

    rev_new, ch_new, grid1 = tracker.peek(f1)
    assert rev_new == 0 and ch_new == 1.0
    tracker.commit(grid1, ch_new)
    assert len(tracker.history) == 2


def test_visual_state_tracker_distinguishes_small_form_typing_and_env_state() -> None:
    tracker = VisualStateTracker()
    base = np.full((720, 1280, 3), 255, dtype=np.uint8)

    # Initial empty form.
    rev0, ch0, obs0 = tracker.peek(base, env_state="URL: /checkout-step-one.html | Focus: body")
    assert rev0 == 0 and not tracker.is_stagnant(obs0)
    tracker.commit(obs0, ch0)

    # Identical frame + identical focus -> truly stagnant revisit.
    rev_same, ch_same, obs_same = tracker.peek(base, env_state="URL: /checkout-step-one.html | Focus: body")
    assert rev_same == 1 and tracker.is_stagnant(obs_same)
    tracker.commit(obs_same, ch_same)

    # Focus moves to First Name input (even before pixels change) -> not a revisit.
    rev_focus, ch_focus, obs_focus = tracker.peek(base, env_state="URL: /checkout-step-one.html | Focus: input#first-name")
    assert rev_focus == 0 and not tracker.is_stagnant(obs_focus)
    tracker.commit(obs_focus, ch_focus)

    # Small typed text (~20x12 dark pixels inside one 16x16 block) on same focus -> detected, not stagnant.
    typed = base.copy()
    typed[240:252, 480:500] = 20
    rev_typed, ch_typed, obs_typed = tracker.peek(typed, env_state="URL: /checkout-step-one.html | Focus: input#first-name")
    assert rev_typed == 0 and not tracker.is_stagnant(obs_typed)
    tracker.commit(obs_typed, ch_typed)

    # Toggle back to an earlier (frame, env) -> detected as revisit.
    rev_loop, _, obs_loop = tracker.peek(base, env_state="URL: /checkout-step-one.html | Focus: input#first-name")
    assert rev_loop == 1 and not tracker.is_stagnant(obs_loop)
