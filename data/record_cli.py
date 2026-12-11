"""Minimal landmark-only recorder for the ISL demo vocabulary (in-app recorder: Phase 6).

Usage: python -m data.record_cli --signer S01 [--glosses configs/lang/isl.yaml] [--reps 20]
Keys: space record the next take, s skip this gloss, q quit. Saves landmarks only, never video.
A reference clip at assets/reference/<language>/<gloss>.mp4 is played before each new gloss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from data.extract import HolisticExtractor
from data.manifest import Sample, append_samples, save_landmarks
from inference.live_demo import draw_landmarks, guidance, text


def consent(signer: str, out: Path) -> bool:
    print(
        f"\nConsent for signer {signer}:\n"
        "  Only body, hand and face landmark coordinates are saved (no video, no images).\n"
        "  They are used to train and evaluate this project's models.\n"
        "  You can ask for your recordings to be deleted at any time (see docs/USER_GUIDE.md).\n"
    )
    ok = input("Do you agree? type 'yes': ").strip().lower() == "yes"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "consent.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "signer_id": signer,
                    "agreed": ok,
                    "video_stored": False,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            )
            + "\n"
        )
    return ok


def play_reference(lang: str, gloss: str) -> None:
    p = Path("assets/reference") / lang / f"{gloss}.mp4"
    if not p.exists():
        return
    cap = cv2.VideoCapture(str(p))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        text(f, f"Reference: {gloss}", (10, 30))
        cv2.imshow("Reference", f)
        cv2.waitKey(33)
    cap.release()
    cv2.destroyWindow("Reference")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True)
    ap.add_argument("--glosses", default="configs/lang/isl.yaml")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--out", default="cache/landmarks/isl_team")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.glosses).read_text())
    out = Path(a.out)
    if not consent(a.signer, out):
        print("No consent recorded: nothing will be saved.")
        return

    ex, cap = HolisticExtractor(), cv2.VideoCapture(a.camera)
    try:
        for gloss in cfg["demo_vocabulary"]:
            play_reference(cfg["language"], gloss)
            take = 0
            while take < a.reps:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("camera not available")
                raw = ex(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img = cv2.flip(frame, 1)
                draw_landmarks(img, raw)
                text(img, f"{gloss}  take {take + 1}/{a.reps}  [space] record  [s] skip", (10, 30))
                if hint := guidance(frame, raw):
                    text(img, hint, (10, 60), 0.6, (0, 215, 255))
                cv2.imshow("Recorder", img)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return
                if key == ord("s"):
                    break
                if key != ord(" "):
                    continue
                for n in (3, 2, 1):  # countdown, keep the landmarker fed with frames
                    t_end = time.time() + 0.7
                    while time.time() < t_end:
                        ok, frame = cap.read()
                        ex(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        img = cv2.flip(frame, 1)
                        text(img, str(n), (290, 260), 3.0)
                        cv2.imshow("Recorder", img)
                        cv2.waitKey(1)
                frames, t_end = [], time.time() + a.seconds
                while time.time() < t_end:
                    ok, frame = cap.read()
                    frames.append(ex(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    img = cv2.flip(frame, 1)
                    cv2.circle(img, (620, 20), 10, (60, 60, 255), -1)
                    cv2.imshow("Recorder", img)
                    cv2.waitKey(1)
                arr = np.stack(frames)
                rel = f"{a.signer}/{gloss.replace(' ', '_')}/{int(time.time() * 1000)}.npz"
                save_landmarks(out, rel, arr)
                append_samples(
                    out / "manifest.csv",
                    [
                        Sample(
                            rel.replace("/", "__"),
                            rel,
                            cfg["language"],
                            gloss,
                            a.signer,
                            "team-recording",
                            "project-internal, consented",
                            len(arr),
                        )
                    ],
                )
                take += 1
    finally:
        cap.release()
        ex.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
