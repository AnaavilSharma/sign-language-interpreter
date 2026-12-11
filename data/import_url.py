"""Add a sign video from the internet (or a local file) to a landmark training set.

The video is downloaded to a temporary file, its landmarks are extracted, and the video is
deleted (landmarks only, as everywhere else). Each video must say who signs in it and under
what licence, so signer-independent splits and licence records stay correct.

  uv run python -m data.import_url --url https://example.org/hello.mp4 --gloss hello \
      --language isl --signer islrtc_01 --licence "CC BY 4.0" --source "example.org"
  uv run python -m data.import_url --file clip.mp4 --gloss hello ...   # already downloaded

--url must point at a video file. For pages such as YouTube, download first with
  uv run --with yt-dlp yt-dlp -f mp4 -o clip.mp4 "<page url>"
then use --file, and only for videos whose licence allows this use.
Optional --start/--end (seconds) cut one sign out of a longer video.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import cv2

from data.extract import VIDEO_EXTS, extract_video
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

MAX_BYTES = 500 * 1024 * 1024


def download(url: str, dst: Path) -> None:
    if not url.startswith(("https://", "http://")):
        raise ValueError("only http(s) URLs are supported")
    req = urllib.request.Request(url, headers={"User-Agent": "signbridge-importer"})
    with urllib.request.urlopen(req, timeout=60) as r:
        ctype = r.headers.get("Content-Type", "")
        if not (ctype.startswith("video/") or ctype == "application/octet-stream"):
            raise ValueError(
                f"URL returned {ctype or 'no content type'}, not a video; for web pages "
                "download with yt-dlp first and pass --file (see --help)"
            )
        size = 0
        with open(dst, "wb") as f:
            while chunk := r.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError("video larger than 500 MB")
                f.write(chunk)


def import_video(
    video: Path,
    out: Path,
    gloss: str,
    language: str,
    signer: str,
    source: str,
    licence: str,
    start: float | None = None,
    end: float | None = None,
) -> Sample:
    arr = extract_video(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    if start is not None or end is not None:
        a = int((start or 0) * fps)
        arr = arr[a : None if end is None else int(end * fps)]
    if len(arr) == 0:
        raise ValueError("no frames extracted")
    digest = hashlib.sha1(video.read_bytes()).hexdigest()[:12]
    rel = f"{signer}/{gloss.replace(' ', '_')}/{digest}_{start or 0}.npz"
    manifest = out / "manifest.csv"
    if manifest.exists() and any(s.path == rel for s in read_manifest(manifest)):
        raise ValueError(f"already imported as {rel}")
    save_landmarks(out, rel, arr)
    s = Sample(
        rel.replace("/", "__"), rel, language, gloss.lower(), signer, source, licence, len(arr)
    )
    append_samples(manifest, [s])
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url")
    g.add_argument("--file")
    ap.add_argument("--gloss", required=True)
    ap.add_argument("--language", required=True)
    ap.add_argument("--signer", required=True, help="ID of the person signing in the video")
    ap.add_argument("--licence", required=True, help="the video's licence, e.g. 'CC BY 4.0'")
    ap.add_argument("--source", required=True, help="where the video came from")
    ap.add_argument("--out", default="cache/landmarks/web")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        if a.url:
            suffix = Path(a.url.split("?")[0]).suffix.lower()
            video = Path(tmp) / f"clip{suffix if suffix in VIDEO_EXTS else '.mp4'}"
            download(a.url, video)
        else:
            video = Path(a.file)
        s = import_video(
            video,
            Path(a.out),
            a.gloss,
            a.language,
            a.signer,
            a.source,
            a.licence,
            start=a.start,
            end=a.end,
        )
    print(f"added {s.gloss!r} ({s.n_frames} frames, signer {s.signer_id}) to {a.out}/manifest.csv")


if __name__ == "__main__":
    main()
