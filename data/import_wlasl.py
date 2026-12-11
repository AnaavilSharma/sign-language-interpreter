"""Import WLASL (ASL, up to 2000 glosses, signer IDs included) from already-downloaded videos.

WLASL ships only video URLs (many on YouTube, some now dead) under the C-UDA licence,
research use only. Manual steps:
  1. git clone https://github.com/dxli94/WLASL datasets/WLASL-repo
  2. Follow its start_kit README to download and preprocess the videos into one folder of
     <video_id>.mp4 files (needs yt-dlp; expect some videos to be missing).
Then:
  uv run python -m data.import_wlasl --json datasets/WLASL-repo/start_kit/WLASL_v0.3.json \
      --videos datasets/WLASL-videos --output cache/landmarks/asl_wlasl [--top 300] --workers 4
Clips are cut to each instance's frame_start/frame_end before extraction is saved.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from data.extract import extract_video
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

LICENCE = "C-UDA (research use only)"


def _job(args: tuple[Path, Path, str, int, int]) -> tuple[str, int | str]:
    video, out_root, rel, start, end = args
    try:
        arr = extract_video(video)
        # WLASL frames are 1-based; end == -1 means "to the end of the video".
        arr = arr[max(0, start - 1) : None if end < 0 else end]
        save_landmarks(out_root, rel, arr)
        return rel, len(arr)
    except Exception as e:
        return rel, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--top", type=int, default=0, help="keep only the first N glosses (0 = all)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    entries = json.loads(Path(a.json).read_text())
    if a.top:
        entries = entries[: a.top]
    out, vids = Path(a.output), Path(a.videos)
    manifest = out / "manifest.csv"
    done = {s.path for s in read_manifest(manifest)} if manifest.exists() else set()
    jobs, meta, missing = [], {}, 0
    for e in entries:
        for inst in e["instances"]:
            video = vids / f"{inst['video_id']}.mp4"
            rel = f"{inst['video_id']}.npz"
            if rel in done:
                continue
            if not video.exists():
                missing += 1
                continue
            meta[rel] = (e["gloss"].lower(), str(inst["signer_id"]))
            jobs.append((video, out, rel, int(inst["frame_start"]), int(inst["frame_end"])))
    print(f"{len(jobs)} clips to extract, {missing} videos missing")
    with Pool(a.workers) as pool:
        for rel, res in pool.imap_unordered(_job, jobs):
            if isinstance(res, str):
                print(f"FAILED {rel}: {res}")
                continue
            gloss, signer = meta[rel]
            append_samples(
                manifest,
                [
                    Sample(
                        f"wlasl_{Path(rel).stem}",
                        rel,
                        "asl",
                        gloss,
                        f"wlasl_{signer}",
                        "WLASL",
                        LICENCE,
                        res,
                    )
                ],
            )


if __name__ == "__main__":
    main()
