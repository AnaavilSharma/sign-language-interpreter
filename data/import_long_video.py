"""Turn a long-form signing video (news, lecture, dictionary reel) into training samples.

Landmarks for the whole video are extracted once and cached (the video itself is not kept).
Samples are then cut from that cache in one of three ways:

  --labels clips.csv   rows "start_s,end_s,gloss": one isolated-sign sample per row.
  --subs video.srt     SRT or WebVTT subtitles: one sentence-level sample per cue
                       (for continuous signing and translation in Phase 4).
  (neither)            the motion segmenter finds candidate signs and writes
                       <out>/<id>.segments.csv with an empty gloss column. Watch the video
                       at those times, fill in the glosses (blank rows are skipped), and
                       re-run with --labels <that file>: extraction is not repeated.

  uv run python -m data.import_long_video --file talk.mp4 --language isl --signer news01 \
      --licence "CC BY 4.0" --source "example.org/talk" [--labels clips.csv | --subs talk.srt]
--url takes a direct video link (see data/import_url.py); for YouTube and similar pages,
download with yt-dlp first (it can also fetch subtitles: --write-subs --sub-format srt).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from data.extract import VIDEO_EXTS, extract_video
from data.import_url import download
from data.manifest import Sample, append_samples, read_manifest, save_landmarks
from data.preprocess import select_points
from inference.segmentation import MotionSegmenter

_TS = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"


def _secs(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_subtitles(text: str) -> list[tuple[float, float, str]]:
    """SRT or WebVTT -> [(start_s, end_s, text)], markup and blank cues dropped."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        m = re.search(_TS + r"\s*-->\s*" + _TS, block)
        if not m:
            continue
        body = block[m.end() :].split("\n", 1)[1] if "\n" in block[m.end() :] else ""
        body = re.sub(r"<[^>]+>", "", body)
        body = " ".join(body.split())
        if body:
            cues.append((_secs(*m.groups()[:4]), _secs(*m.groups()[4:]), body))
    return cues


def read_labels(path: Path) -> list[tuple[float, float, str]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        (float(r["start_s"]), float(r["end_s"]), r["gloss"].strip())
        for r in rows
        if r.get("gloss", "").strip()
    ]


def motion_segments(raw: np.ndarray, fps: float) -> list[tuple[float, float]]:
    seg = MotionSegmenter()
    spans = []
    for pts in select_points(raw):
        if seg.push(pts) is not None:
            a, b = seg.last_span
            spans.append((round(a / fps, 2), round(b / fps, 2)))
    return spans


def video_fps(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(fps)


def cached_landmarks(video: Path, out: Path) -> tuple[str, np.ndarray, float]:
    """Extract once per video (keyed by content hash); later runs reuse the cache."""
    h = hashlib.sha1()
    with open(video, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    vid = h.hexdigest()[:12]
    cache = out / "_full" / f"{vid}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return vid, z["landmarks"], float(z["fps"])
    print(f"extracting landmarks from {video.name} (slow: roughly real time on a laptop CPU)")
    raw, fps = extract_video(video, progress=True), video_fps(video)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, landmarks=raw, fps=fps)
    return vid, raw, fps


def cut_samples(
    raw: np.ndarray,
    fps: float,
    spans: list[tuple[float, float, str]],
    out: Path,
    vid: str,
    language: str,
    signer: str,
    source: str,
    licence: str,
) -> list[Sample]:
    manifest = out / "manifest.csv"
    done = {s.path for s in read_manifest(manifest)} if manifest.exists() else set()
    samples = []
    for a, b, text in spans:
        i, j = int(a * fps), min(len(raw), int(round(b * fps)))
        rel = f"{vid}/{i:07d}_{j:07d}.npz"
        if j - i < 4 or rel in done:
            continue
        save_landmarks(out, rel, raw[i:j])
        samples.append(
            Sample(
                rel.replace("/", "__"), rel, language, text.lower(), signer, source, licence, j - i
            )
        )
    append_samples(manifest, samples)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url")
    g.add_argument("--file")
    lab = ap.add_mutually_exclusive_group()
    lab.add_argument("--labels", help="CSV with start_s,end_s,gloss")
    lab.add_argument("--subs", help="SRT or WebVTT subtitle file")
    ap.add_argument("--language", required=True)
    ap.add_argument("--signer", required=True, help="ID of the person signing in the video")
    ap.add_argument("--licence", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="cache/landmarks/longform")
    a = ap.parse_args()
    out = Path(a.out)

    with tempfile.TemporaryDirectory() as tmp:
        if a.url:
            suffix = Path(a.url.split("?")[0]).suffix.lower()
            video = Path(tmp) / f"video{suffix if suffix in VIDEO_EXTS else '.mp4'}"
            download(a.url, video)
        else:
            video = Path(a.file)
        vid, raw, fps = cached_landmarks(video, out)

    if a.labels or a.subs:
        spans = (
            read_labels(Path(a.labels)) if a.labels else parse_subtitles(Path(a.subs).read_text())
        )
        s = cut_samples(raw, fps, spans, out, vid, a.language, a.signer, a.source, a.licence)
        print(
            f"added {len(s)} samples ({len({x.gloss for x in s})} distinct labels)"
            f" to {out}/manifest.csv"
        )
        return
    seg_file = out / f"{vid}.segments.csv"
    with open(seg_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "gloss"])
        w.writerows((x, y, "") for x, y in motion_segments(raw, fps))
    print(
        f"wrote candidate sign segments to {seg_file}: fill in the gloss column, then re-run "
        f"with --labels {seg_file}"
    )


if __name__ == "__main__":
    main()
