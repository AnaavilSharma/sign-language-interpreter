"""MediaPipe Holistic landmark extraction: video frames -> (T, 543, 3) arrays, NaN = missing.

Batch usage (one .npz per video plus manifest rows; re-running skips finished videos):
  python -m data.extract --input /path/to/INCLUDE --output cache/landmarks/include \
      --language isl --source INCLUDE --licence "CC BY 4.0" [--signer-regex '...'] [--workers 4]
The gloss is the video's parent folder name with any "12. " prefix removed.
"""

from __future__ import annotations

import argparse
import re
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from data import layout as L
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "assets/mediapipe/holistic_landmarker.task"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _points(lms: Any) -> list[Any]:
    if not lms:
        return []
    return list(lms[0]) if isinstance(lms[0], list) else list(lms)


class HolisticExtractor:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing: run scripts/setup.sh first")
        v = mp.tasks.vision
        opts = v.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=v.RunningMode.VIDEO,
        )
        self.lm = v.HolisticLandmarker.create_from_options(opts)
        self.last_ts = -1

    def __call__(self, rgb: np.ndarray, ts_ms: int | None = None) -> np.ndarray:
        """One RGB frame (H, W, 3) uint8 -> (543, 3) float32."""
        ts = self.last_ts + 33 if ts_ms is None else max(int(ts_ms), self.last_ts + 1)
        self.last_ts = ts
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.lm.detect_for_video(img, ts)
        out = np.full((L.N_RAW, 3), np.nan, np.float32)
        for start, lms, n in (
            (L.FACE0, r.face_landmarks, 468),
            (L.LHAND0, r.left_hand_landmarks, 21),
            (L.POSE0, r.pose_landmarks, 33),
            (L.RHAND0, r.right_hand_landmarks, 21),
        ):
            pts = _points(lms)[:n]
            if pts:
                out[start : start + len(pts)] = [(p.x, p.y, p.z) for p in pts]
        return out

    def close(self) -> None:
        self.lm.close()


def extract_video(
    path: str | Path, model_path: str | Path = DEFAULT_MODEL, progress: bool = False
) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ex = HolisticExtractor(model_path)
    frames, i = [], 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[1] > 960:  # 1080p input is ~4x slower and gives no better landmarks
                bgr = cv2.resize(bgr, (960, round(bgr.shape[0] * 960 / bgr.shape[1])))
            frames.append(ex(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int(i * 1000 / fps)))
            i += 1
            if progress and i % 1000 == 0:
                print(f"  {i} frames ({i / fps / 60:.1f} min of video)", flush=True)
    finally:
        cap.release()
        ex.close()
    return np.stack(frames) if frames else np.zeros((0, L.N_RAW, 3), np.float32)


def gloss_from_path(p: Path) -> str:
    # INCLUDE keeps spare takes of a sign in "<sign>/Extra/".
    d = p.parent.parent if p.parent.name.lower() == "extra" else p.parent
    return re.sub(r"^\d+\.\s*", "", d.name).strip().lower()


def _job(args: tuple[Path, Path, str]) -> tuple[str, np.ndarray | str]:
    video, out_root, rel = args
    try:
        arr = extract_video(video)
        save_landmarks(out_root, rel, arr)
        return rel, arr
    except Exception as e:  # one bad video must not stop a multi-hour batch
        return rel, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--language", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--licence", required=True)
    ap.add_argument("--signer-regex", help="regex on the relative path; group 1 is the signer ID")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    src, out = Path(a.input), Path(a.output)
    manifest = out / "manifest.csv"
    done = {s.path for s in read_manifest(manifest)} if manifest.exists() else set()
    videos = sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    jobs = []
    for v in videos:
        rel = str(v.relative_to(src).with_suffix(".npz"))
        if rel not in done:
            jobs.append((v, out, rel))
    print(f"{len(videos)} videos, {len(jobs)} to extract")
    by_rel = {rel: v for v, _, rel in jobs}
    with Pool(a.workers) as pool:
        for k, (rel, res) in enumerate(pool.imap_unordered(_job, jobs), 1):
            if isinstance(res, str):
                print(f"FAILED {rel}: {res}")
                continue
            v = by_rel[rel]
            m = re.search(a.signer_regex, rel) if a.signer_regex else None
            signer = m.group(1) if m else "unknown"
            append_samples(
                manifest,
                [
                    Sample(
                        rel.replace("/", "__"),
                        rel,
                        a.language,
                        gloss_from_path(v),
                        signer,
                        a.source,
                        a.licence,
                        len(res),
                    )
                ],
            )
            if k % 50 == 0:
                print(f"{k}/{len(jobs)}")


if __name__ == "__main__":
    main()
