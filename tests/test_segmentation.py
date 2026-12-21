import numpy as np

from data import layout as L
from inference.segmentation import MotionSegmenter, PredictionSmoother, SegmenterConfig


def frame(hand_x: float | None) -> np.ndarray:
    pts = np.full((L.N_SEL, 2), np.nan, np.float32)
    pts[L.P_LSHOULDER] = (0.6, 0.6)
    pts[L.P_RSHOULDER] = (0.4, 0.6)
    if hand_x is not None:
        pts[L.SL_RH] = (hand_x, 0.4)
    return pts


def run(frames):
    seg = MotionSegmenter()
    return [s for s in (seg.push(f) for f in frames) if s is not None]


def test_one_sign_between_rests():
    still = [frame(None)] * 10
    moving = [frame(0.3 + 0.02 * i) for i in range(25)]
    hold = [frame(0.3 + 0.02 * 24)] * 10
    segs = run(still + moving + hold + still)
    assert len(segs) == 1
    assert 20 <= len(segs[0]) <= 35


def test_two_signs_separated_by_stillness():
    pause = SegmenterConfig().end_frames + 3  # a pause longer than the end-of-sign rule
    a = [frame(0.3 + 0.02 * i) for i in range(20)]
    hold = [frame(0.3 + 0.02 * 19)] * pause
    b = [frame(0.7 - 0.02 * i) for i in range(20)]
    segs = run([frame(None)] * 5 + a + hold + b + [frame(None)] * pause)
    assert len(segs) == 2


def test_short_hold_inside_a_sign_does_not_split_it():
    # INCLUDE signers hold for 6-8 frames mid-sign (HELLO); that is one sign, not two.
    a = [frame(0.3 + 0.02 * i) for i in range(15)]
    hold = [frame(0.3 + 0.02 * 14)] * 8
    b = [frame(0.58 - 0.02 * i) for i in range(15)]
    segs = run([frame(None)] * 5 + a + hold + b + [frame(None)] * 20)
    assert len(segs) == 1


def test_tiny_jitter_never_starts_a_sign():
    r = np.random.default_rng(0)
    segs = run([frame(0.5 + r.normal(0, 0.0005)) for _ in range(100)])
    assert segs == []


def test_long_sign_is_cut_at_max_len():
    segs = run([frame(0.2 + 0.01 * (i % 50)) for i in range(200)])
    assert segs and all(len(s) <= 90 for s in segs)


def test_smoother_threshold_and_repeat_suppression():
    s = PredictionSmoother(threshold=0.5, repeat_gap_s=1.0)
    assert s.accept("hello", 0.3, 0.0) is None
    assert s.accept("hello", 0.9, 0.0) is not None
    assert s.accept("hello", 0.9, 0.5) is None  # repeat within the gap
    assert s.accept("water", 0.9, 0.6) is not None
    assert s.accept("hello", 0.9, 0.7) is not None  # different from the last accepted
