import numpy as np

from data import layout as L
from data.augment import Augmenter
from data.preprocess import (
    N_FEATURES,
    build_features,
    canonicalize,
    fit_length,
    is_left_dominant,
    mirror,
    normalize,
    preprocess,
    select_points,
)
from data.synthetic import Signer, generate_clip

RIGHT = Signer("r", 1.0, 0.5, 0.6, False, 1.0)
LEFT = Signer("l", 1.0, 0.5, 0.6, True, 1.0)


def clip(signer=RIGHT, c=3, seed=0):
    return generate_clip(c, signer, np.random.default_rng(seed))


def test_layout():
    assert L.N_SEL == 73
    assert sorted(L.MIRROR_PERM) == list(range(L.N_SEL))
    assert (L.MIRROR_PERM[L.MIRROR_PERM] == np.arange(L.N_SEL)).all()  # an involution


def test_normalize_centres_and_scales_on_shoulders():
    pts = normalize(select_points(clip()))
    mid = (pts[:, L.P_LSHOULDER] + pts[:, L.P_RSHOULDER]) / 2
    width = np.linalg.norm(pts[:, L.P_LSHOULDER] - pts[:, L.P_RSHOULDER], axis=-1)
    assert np.abs(mid).max() < 0.05
    assert abs(np.median(width) - 1) < 1e-4


def test_left_handed_signer_is_mirrored_to_canonical():
    r = canonicalize(select_points(clip(RIGHT, seed=1)))
    l_ = canonicalize(select_points(clip(LEFT, seed=1)))
    # Same seed, same motion: after canonicalising, the dominant hand is in the right slot
    # and the normalised features match.
    assert np.isnan(l_[:, L.SL_LH, 0]).all() == np.isnan(r[:, L.SL_LH, 0]).all()
    fr, _ = build_features(normalize(r))
    fl, _ = build_features(normalize(l_))
    assert np.allclose(fr, fl, atol=1e-3)


def test_jitter_on_a_resting_hand_does_not_make_it_dominant():
    t = np.linspace(0, 1, 60)
    pts = np.full((60, L.N_SEL, 2), 0.5, np.float32)
    pts[:, L.SL_RH, 1] -= 0.2 * np.sin(np.pi * t)[:, None]  # right hand rises once and returns
    rng = np.random.default_rng(0)
    pts[:, L.SL_LH] += rng.normal(0, 0.015, (60, 1, 2))  # left hand rests, tracked badly
    assert not is_left_dominant(pts)
    assert is_left_dominant(mirror(pts))


def test_mirror_twice_is_identity():
    pts = select_points(clip())
    assert np.allclose(mirror(mirror(pts)), pts, equal_nan=True)


def test_missing_hand_is_flagged_not_nan():
    pts = select_points(clip())
    pts[:, L.SL_LH] = np.nan
    feats, mask = build_features(normalize(pts))
    assert feats.shape[1] == N_FEATURES
    assert np.isfinite(feats).all()
    presence = feats[:, 3 * L.N_SEL * 2 : 3 * L.N_SEL * 2 + 3]
    assert (presence[:, 0] == 0).all()  # left hand never present
    assert mask.sum() == (~np.isnan(pts[:, L.SL_RH, 0]).all(1)).sum()


def test_velocity_zero_across_missing_frames():
    pts = normalize(select_points(clip()))
    feats, _ = build_features(pts)
    vel = feats[:, L.N_SEL * 2 : L.N_SEL * 4].reshape(len(pts), L.N_SEL, 2)
    first_hand = int(np.argmax(~np.isnan(pts[:, L.SL_RH, 0]).all(1)))
    assert (vel[first_hand, L.SL_RH] == 0).all()  # hand appears: no invented velocity


def test_fit_length_trims_subsamples_and_pads():
    feats = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)
    mask = np.ones(100, bool)
    mask[:10] = False
    x, m = fit_length(feats, mask, 64)
    assert x.shape == (64, 4) and m.all()
    assert x[0, 0] == feats[10, 0] and x[-1, 0] == feats[99, 0]
    x, m = fit_length(feats[:20], np.ones(20, bool), 64)
    assert m.sum() == 20 and (x[20:] == 0).all()


def test_preprocess_end_to_end_with_augment():
    aug = Augmenter(seed=0)
    for s in range(20):
        x, m = preprocess(clip(seed=s), 64, aug)
        assert x.shape == (64, N_FEATURES) and np.isfinite(x).all() and m.any()


def test_augment_is_deterministic_with_seed():
    pts = canonicalize(select_points(clip()))
    a = Augmenter(seed=5)(pts.copy())
    b = Augmenter(seed=5)(pts.copy())
    assert np.array_equal(a, b, equal_nan=True)
    assert a.shape[1:] == (L.N_SEL, 2)
