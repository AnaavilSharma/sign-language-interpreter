import numpy as np

from data import layout as L
from data.augment import HIPS, AugmentConfig, Augmenter


def body(t: int = 20) -> np.ndarray:
    p = np.zeros((t, L.N_SEL, 2), np.float32) + 0.5
    p[:, L.P_LSHOULDER] = (0.6, 0.4)
    p[:, L.P_RSHOULDER] = (0.4, 0.4)  # shoulder width 0.2
    p[:, L.SL_RH, 1] = 0.5  # right hand near the chest
    p[:, L.SL_LH, 1] = 1.1  # left hand resting low, 3.5 shoulder widths below
    return p


def test_seated_view_hides_hips_and_low_hands_only() -> None:
    cfg = AugmentConfig(hide_hips_p=1.0, crop_bottom_p=1.0, crop_bottom_sw=(2.0, 2.0))
    out = Augmenter(cfg, seed=0)._seated(body())
    assert np.isnan(out[:, HIPS]).all()
    assert np.isnan(out[:, L.SL_LH]).all()  # wrist below the frame edge: whole hand lost
    assert not np.isnan(out[:, L.SL_RH]).any()
    assert not np.isnan(out[:, L.P_LSHOULDER]).any()


def test_seated_view_off_leaves_points_alone() -> None:
    cfg = AugmentConfig(hide_hips_p=0.0, crop_bottom_p=0.0)
    p = body()
    assert np.array_equal(Augmenter(cfg, seed=0)._seated(p), p)
