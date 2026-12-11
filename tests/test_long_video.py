from pathlib import Path

import numpy as np

from data.import_long_video import cut_samples, motion_segments, parse_subtitles, read_labels
from data.manifest import read_manifest
from data.synthetic import generate_clip, make_signers


def test_parse_srt_and_vtt() -> None:
    srt = (
        "1\n00:00:01,000 --> 00:00:02,500\nHello <i>there</i>\n\n"
        "2\n00:01:00,000 --> 00:01:03,000\nHow are\nyou?\n"
    )
    assert parse_subtitles(srt) == [(1.0, 2.5, "Hello there"), (60.0, 63.0, "How are you?")]
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start\nHi\n\n"
        "00:00:03.000 --> 00:00:04.000\n\n"
    )
    assert parse_subtitles(vtt) == [(1.0, 2.0, "Hi")]


def test_labels_skip_blank_glosses(tmp_path: Path) -> None:
    p = tmp_path / "l.csv"
    p.write_text("start_s,end_s,gloss\n1.0,2.0,hello\n3.0,4.0,\n5,6, water \n")
    assert read_labels(p) == [(1.0, 2.0, "hello"), (5.0, 6.0, "water")]


def test_motion_segments_find_each_sign_in_a_long_stream() -> None:
    rng = np.random.default_rng(0)
    signer = make_signers(1)[0]
    raw = np.concatenate([generate_clip(c, signer, rng, pad=15) for c in (0, 1, 2, 3)])
    spans = motion_segments(raw, fps=30.0)
    assert len(spans) == 4
    assert all(0 <= a < b <= len(raw) / 30 for a, b in spans)
    assert all(b1 <= a2 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False))


def test_cut_samples_writes_manifest_once(tmp_path: Path) -> None:
    raw = np.zeros((300, 543, 3), np.float32)
    spans = [(1.0, 2.0, "Hello"), (2.0, 3.5, "thank you"), (9.9, 20.0, "too short")]
    args = (raw, 30.0, spans, tmp_path, "vid", "isl", "s1", "test", "CC0")
    first = cut_samples(*args)
    assert [(s.gloss, s.n_frames) for s in first] == [("hello", 30), ("thank you", 45)]
    assert cut_samples(*args) == []  # re-running adds nothing twice
    assert len(read_manifest(tmp_path / "manifest.csv")) == 2
