"""Augmentation on canonical selected points (T, 73, 2), in image coordinates, NaN = missing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data import layout as L
from data.preprocess import mirror

HIPS = [L._sel(L.POSE0 + 23), L._sel(L.POSE0 + 24)]


@dataclass
class AugmentConfig:
    rotate_deg: float = 15.0
    scale: tuple[float, float] = (0.85, 1.15)
    shear: float = 0.15
    translate: float = 0.05
    speed: tuple[float, float] = (0.8, 1.25)
    time_warp: float = 0.2
    drop_frame_p: float = 0.1
    # The live segmenter cuts signs a little early or late; whole clips never show that (D33).
    trim_p: float = 0.5
    trim_max: float = 0.2  # most of the clip cut from each end
    jitter_std: float = 0.003
    mask_hand_p: float = 0.1
    mask_face_p: float = 0.15
    mirror_p: float = 0.1
    # Seated laptop users: hips hidden, and the frame cut off somewhere between the chest and
    # where resting hands are (INCLUDE signers stand, whole body in view; D31).
    hide_hips_p: float = 0.5
    crop_bottom_p: float = 0.5
    crop_bottom_sw: tuple[float, float] = (1.2, 3.5)  # frame edge, shoulder widths below shoulders


class Augmenter:
    def __init__(self, cfg: AugmentConfig | None = None, seed: int | None = None) -> None:
        self.cfg = cfg or AugmentConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        c, r = self.cfg, self.rng
        pts = self._time(self._trim(pts))
        pts = self._seated(pts)
        # Spatial: rotation, scale, shear, translation about the visible-points centre.
        centre = np.nanmean(pts.reshape(-1, 2), axis=0)
        if np.isnan(centre).any():
            return pts
        a = np.deg2rad(r.uniform(-c.rotate_deg, c.rotate_deg))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        sh = np.array([[1, r.uniform(-c.shear, c.shear)], [r.uniform(-c.shear, c.shear), 1]])
        m = rot @ sh * r.uniform(*c.scale)
        shift = r.uniform(-c.translate, c.translate, 2)
        pts = (pts - centre) @ m.T + centre + shift
        pts = pts + r.normal(0, c.jitter_std, pts.shape)
        if r.random() < c.mask_hand_p:  # hide the non-dominant hand for a random span
            t0 = r.integers(0, len(pts))
            pts[t0 : t0 + r.integers(1, len(pts) + 1), L.SL_LH] = np.nan
        if r.random() < c.mask_face_p:
            pts[:, L.SL_FACE] = np.nan
        if r.random() < c.mirror_p:
            pts = mirror(pts)
        return pts.astype(np.float32)

    def _seated(self, pts: np.ndarray) -> np.ndarray:
        c, r = self.cfg, self.rng
        pts = pts.copy()
        if r.random() < c.hide_hips_p:
            pts[:, HIPS] = np.nan
        if r.random() < c.crop_bottom_p:
            ls, rs = pts[:, L.P_LSHOULDER], pts[:, L.P_RSHOULDER]
            sw = np.nanmedian(np.linalg.norm(ls - rs, axis=-1))
            sy = np.nanmedian((ls[:, 1] + rs[:, 1]) / 2)
            if np.isfinite(sw) and np.isfinite(sy):
                edge = sy + r.uniform(*c.crop_bottom_sw) * sw
                for hand in (L.SL_LH, L.SL_RH):  # a hand whose wrist is out of frame is lost
                    out = pts[:, hand][:, L.WRIST, 1] > edge
                    pts[out, hand] = np.nan
                pts[pts[..., 1] > edge] = np.nan
        return pts

    def _trim(self, pts: np.ndarray) -> np.ndarray:
        c, r, n = self.cfg, self.rng, len(pts)
        a, b = (int(r.uniform(0, c.trim_max) * n) for _ in range(2))
        return pts[a : n - b] if r.random() < c.trim_p and n - a - b >= 8 else pts

    def _time(self, pts: np.ndarray) -> np.ndarray:
        c, r = self.cfg, self.rng
        t = len(pts)
        if t < 4:
            return pts
        new_t = max(4, int(round(t * r.uniform(*c.speed))))
        u = np.linspace(0, 1, new_t)
        # Monotonic time warp: u -> u + a*sin(pi*u) stays within [0, 1] for |a| < 1/pi.
        u = np.clip(u + r.uniform(-c.time_warp, c.time_warp) * np.sin(np.pi * u) / np.pi, 0, 1)
        idx = np.round(u * (t - 1)).astype(int)
        keep = r.random(new_t) >= c.drop_frame_p
        if keep.sum() >= 4:
            idx = idx[keep]
        return pts[idx]
