import numpy as np

from inference.pipeline import Resampler


def test_resampler_turns_12_5_fps_into_25_fps_with_interpolation() -> None:
    r = Resampler(25.0)
    out = []
    for i in range(5):  # 80 ms apart = 12.5 FPS
        out += r.push(i * 80.0, np.full((2,), float(i)))
    assert len(out) == 9  # t = 0, 40, 80, ..., 320
    assert np.allclose([o[0] for o in out], np.arange(9) / 2)


def test_resampler_handles_missing_points_and_gaps() -> None:
    r = Resampler(25.0)
    r.push(0.0, np.array([0.0, np.nan]))
    out = r.push(120.0, np.array([3.0, 5.0]))  # t = 40, 80, 120
    assert np.allclose([o[0] for o in out], [1.0, 2.0, 3.0])
    assert np.isnan(out[0][1]) and out[1][1] == 5.0  # nearer frame wins where one side is missing
    assert r.push(120.0, np.array([3.0, 5.0])) == []  # duplicate time: nothing new
    assert (
        len(r.push(5000.0, np.array([2.0, 2.0]))) == 1
    )  # after a long gap: restart, no invented frames
