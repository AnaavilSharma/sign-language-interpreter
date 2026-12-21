"""Draws signs as an animated skeleton (hands, arms, face) from landmark clips.

A plan is a list of items: a gloss with a reference clip, or "#WORD" to fingerspell. Clips are
joined with short transitions. Fingerspelling shows letter cards until per-letter clips exist
(assets/reference/<lang>/letters/<A>.npz), which are then used automatically.
"""

from __future__ import annotations

import cv2
import numpy as np

from data import layout as L
from data.preprocess import normalize, stitch

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]  # fmt: skip
# Pose slots in the selected layout: 0 nose, 1/2 shoulders, 3/4 elbows, 5/6 wrists, 7/8 hips.
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8)]
SIZE = 360
BG, BODY, LH, RH, FACE = (
    (32, 32, 32),
    (200, 200, 200),
    (80, 200, 255),
    (120, 255, 120),
    (230, 230, 230),
)


def _pt(p: np.ndarray) -> tuple[int, int] | None:
    if not np.isfinite(p).all():
        return None
    # Units are shoulder widths from the shoulder midpoint; fits about -2.2 (above head) to 4.
    return int(SIZE / 2 + p[0] * 55), int(SIZE * 0.34 + p[1] * 55)


def _line(img: np.ndarray, a: np.ndarray, b: np.ndarray, color: tuple, w: int) -> None:
    pa, pb = _pt(a), _pt(b)
    if pa and pb:
        cv2.line(img, pa, pb, color, w, cv2.LINE_AA)


def draw(pts: np.ndarray, caption: str = "") -> np.ndarray:
    """One normalised frame (73, 2) -> BGR image."""
    img = np.full((SIZE, SIZE, 3), BG, np.uint8)
    pose = pts[L.SL_POSE]
    for i, j in POSE_EDGES:
        _line(img, pose[i], pose[j], BODY, 4)
    for sl, col in ((L.SL_LH, LH), (L.SL_RH, RH)):
        hand = pts[sl]
        for i, j in HAND_EDGES:
            _line(img, hand[i], hand[j], col, 2)
        if np.isfinite(pose[5 if sl == L.SL_LH else 6]).all():
            _line(img, pose[5 if sl == L.SL_LH else 6], hand[0], col, 2)  # wrist to hand
    for p in pts[L.SL_FACE]:
        q = _pt(p)
        if q:
            cv2.circle(img, q, 2, FACE, -1, cv2.LINE_AA)
    if caption:
        white = (255, 255, 255)
        cv2.putText(img, caption, (12, SIZE - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2,
                    cv2.LINE_AA)  # fmt: skip
    return img


def letter_card(ch: str, word: str, frames: int = 12) -> list[np.ndarray]:
    img = np.full((SIZE, SIZE, 3), BG, np.uint8)
    cv2.putText(img, ch, (SIZE // 2 - 45, SIZE // 2 + 45), cv2.FONT_HERSHEY_DUPLEX, 4.5,
                (80, 200, 255), 6, cv2.LINE_AA)  # fmt: skip
    cv2.putText(img, f"fingerspell: {word}", (12, SIZE - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
    return [img] * frames


def compose(
    plan: list[str], library: dict[str, np.ndarray], letters: dict[str, np.ndarray] | None = None
) -> list[np.ndarray]:
    """Plan -> frames. Consecutive signs are joined with transitions; letters as cards."""
    letters = letters or {}
    frames: list[np.ndarray] = []
    run: list[np.ndarray] = []
    names: list[tuple[str, int]] = []
    rng = np.random.default_rng(0)

    def flush() -> None:
        if not run:
            return
        seq = stitch(run, rng, gap=(5, 5))
        bounds, k = [], 0
        for name, n in names:  # caption each frame with the sign being shown
            bounds.append((k, k + n, name))
            k += n + 5
        for t, f in enumerate(seq):
            cap = next((nm for a, b, nm in bounds if a <= t < b), "")
            frames.append(draw(f, cap))
        run.clear()
        names.clear()

    for item in plan:
        if item.startswith("#"):
            word = item[1:]
            for ch in word:
                if ch in letters:
                    run.append(normalize(letters[ch]))
                    names.append((ch, len(letters[ch])))
                else:
                    flush()
                    frames += letter_card(ch, word)
        elif item in library:
            clip = normalize(library[item])
            run.append(clip)
            names.append((item, len(clip)))
    flush()
    return frames


def play(
    frames: list[np.ndarray], fps: int = 30, window: str = "Sign Language Interpreter: signs"
) -> None:
    for f in frames:
        cv2.imshow(window, f)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
            break


def save(frames: list[np.ndarray], path: str, fps: int = 30) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    out = cv2.VideoWriter(path, fourcc, fps, (SIZE, SIZE))
    for f in frames:
        out.write(f)
    out.release()
