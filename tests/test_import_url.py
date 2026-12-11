from pathlib import Path

import cv2
import numpy as np
import pytest

from data.extract import DEFAULT_MODEL
from data.import_url import download, import_video
from data.manifest import read_manifest


def test_rejects_non_http_urls(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        download("file:///etc/passwd", tmp_path / "x.mp4")


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="MediaPipe model not downloaded")
def test_import_local_video_cuts_and_dedupes(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()
    out = tmp_path / "web"
    s = import_video(video, out, "Hello", "isl", "web01", "test", "CC0", start=1.0, end=2.0)
    assert s.n_frames == 10 and s.gloss == "hello"
    assert [r.signer_id for r in read_manifest(out / "manifest.csv")] == ["web01"]
    with pytest.raises(ValueError):
        import_video(video, out, "Hello", "isl", "web01", "test", "CC0", start=1.0, end=2.0)
