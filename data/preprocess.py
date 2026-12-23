"""Landmark preprocessing shared by training and live inference.

raw (T, 543, 3) -> selected xy points (T, 73, 2) -> canonical dominant hand -> centred on
the shoulder midpoint, scaled by shoulder width -> per-frame features (T, F).
Missing points stay NaN until features are built; the model then sees zeros plus explicit
presence flags, and velocities that touch a missing frame are zeroed rather than invented.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from data import layout as L

N_PRESENCE = 3
N_DIST = 8
N_FEATURES = 3 * L.N_SEL * 2 + N_PRESENCE + N_DIST  # pos + vel + acc, flags, distances


def select_points(raw: np.ndarray) -> np.ndarray:
    """(T, 543, >=2) -> (T, 73, 2) float32, NaN where missing."""
    return raw[:, L.SELECTED, :2].astype(np.float32)


def mirror(pts: np.ndarray, centre_x: float = 0.5) -> np.ndarray:
    """Horizontal flip that also swaps left/right body parts."""
    out = pts[:, L.MIRROR_PERM].copy()
    out[..., 0] = 2 * centre_x - out[..., 0]
    return out


def _hand_score(hand: np.ndarray) -> float:
    """How far the hand strays from its usual place, summed over frames. Frame-to-frame path
    length counted tracking jitter as motion, so a resting hand could win (D34)."""
    centre = hand[~np.isnan(hand[:, L.WRIST, 0])].mean(1)
    motion = float(np.abs(centre - np.median(centre, 0)).sum()) if len(centre) else 0.0
    return motion + 0.01 * len(centre)


def is_left_dominant(pts: np.ndarray) -> bool:
    return _hand_score(pts[:, L.SL_LH]) > _hand_score(pts[:, L.SL_RH])


def canonicalize(pts: np.ndarray) -> np.ndarray:
    """Mirror left-dominant signing so the dominant hand is always in the right-hand slot."""
    return mirror(pts) if is_left_dominant(pts) else pts


def normalize(pts: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint and scale by the median shoulder width."""
    ls, rs = pts[:, L.P_LSHOULDER], pts[:, L.P_RSHOULDER]
    ok = ~(np.isnan(ls[:, 0]) | np.isnan(rs[:, 0]))
    if ok.any():
        mid = (ls + rs) / 2
        mid[~ok] = np.nanmean(mid[ok], axis=0)
        scale = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=-1)))
    else:  # no shoulders at all: fall back to the cloud of visible points
        flat = pts.reshape(-1, 2)
        flat = flat[~np.isnan(flat[:, 0])]
        if len(flat) == 0:
            return pts.copy()
        mid = np.broadcast_to(flat.mean(0), (len(pts), 2))
        scale = float(flat.std(0).mean()) * 4
    return ((pts - mid[:, None]) / max(scale, 1e-3)).astype(np.float32)


def _diff(x: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    v = np.zeros_like(valid)
    v[1:] = valid[1:] & valid[:-1]
    d[~v] = 0.0
    return d, v


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(a - b, axis=-1)
    return np.nan_to_num(d, nan=0.0)


def build_features(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised (T, 73, 2) -> features (T, N_FEATURES), frame mask (T,) of hand-present frames."""
    valid = ~np.isnan(pts[..., 0])
    vel, vvalid = _diff(np.nan_to_num(pts), valid)
    acc, _ = _diff(vel, vvalid)
    lh_on = valid[:, L.SL_LH].any(1)
    rh_on = valid[:, L.SL_RH].any(1)
    face_on = valid[:, L.SL_FACE].any(1)

    lh, rh = pts[:, L.SL_LH], pts[:, L.SL_RH]
    nose = pts[:, L.P_NOSE]
    mouth = (pts[:, L.P_MOUTH[0]] + pts[:, L.P_MOUTH[1]]) / 2
    dist = np.stack(
        [
            _dist(rh[:, L.INDEX_TIP], nose),
            _dist(rh[:, L.INDEX_TIP], mouth),
            _dist(rh[:, L.WRIST], nose),
            _dist(lh[:, L.INDEX_TIP], nose),
            _dist(lh[:, L.INDEX_TIP], mouth),
            _dist(rh[:, L.WRIST], lh[:, L.WRIST]),
            _dist(rh[:, L.INDEX_TIP], lh[:, L.INDEX_TIP]),
            _dist(rh[:, L.THUMB_TIP], lh[:, L.INDEX_TIP]),
        ],
        axis=1,
    )
    t = len(pts)
    feats = np.concatenate(
        [
            np.nan_to_num(pts).reshape(t, -1),
            vel.reshape(t, -1),
            acc.reshape(t, -1),
            np.stack([lh_on, rh_on, face_on], 1).astype(np.float32),
            dist,
        ],
        axis=1,
    ).astype(np.float32)
    return feats, lh_on | rh_on


def fit_length(feats: np.ndarray, mask: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop hand-less frames, subsample uniformly if too long, right-pad to max_len."""
    if mask.any():
        feats = feats[mask]
    if len(feats) > max_len:
        feats = feats[np.linspace(0, len(feats) - 1, max_len).round().astype(int)]
    out = np.zeros((max_len, feats.shape[1]), np.float32)
    out[: len(feats)] = feats
    m = np.zeros(max_len, bool)
    m[: len(feats)] = True
    return out, m


Augment = Callable[[np.ndarray], np.ndarray]


def preprocess(
    raw: np.ndarray, max_len: int, augment: Augment | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Full pipeline: raw (T, 543, 3) -> model input (max_len, F), mask (max_len,)."""
    pts = canonicalize(select_points(raw))
    if augment is not None:
        pts = augment(pts)
    feats, mask = build_features(normalize(pts))
    return fit_length(feats, mask, max_len)


def stitch(
    clips: list[np.ndarray], rng: np.random.Generator, gap: tuple[int, int] = (3, 7)
) -> np.ndarray:
    """Join (T, 73, 2) clips with linear transitions between the last and first visible poses."""
    parts = [clips[0]]
    for nxt in clips[1:]:
        a, b = parts[-1][-1], nxt[0]
        n = int(rng.integers(gap[0], gap[1] + 1))
        w = np.linspace(0, 1, n + 2)[1:-1, None, None]
        parts.append((1 - w) * a[None] + w * b[None])  # NaN where either end is missing
        parts.append(nxt)
    return np.concatenate(parts).astype(np.float32)
