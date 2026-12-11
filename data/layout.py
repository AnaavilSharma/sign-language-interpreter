"""Landmark layout.

Raw landmarks are stored in the 543-point MediaPipe Holistic layout used by the Google
Kaggle ASL datasets, so those datasets load without re-extraction:
face 0-467, left hand 468-488, pose 489-521, right hand 522-542. Missing points are NaN.
"""

from __future__ import annotations

import numpy as np

N_RAW = 543
FACE0, LHAND0, POSE0, RHAND0 = 0, 468, 489, 522

# Small face subset for non-manual markers: lips, eyebrows, eyes (FaceMesh indices).
FACE_IDX = [
    61,
    291,
    0,
    17,
    13,
    14,
    78,
    308,
    70,
    105,
    107,
    336,
    334,
    300,
    33,
    133,
    159,
    145,
    362,
    263,
    386,
    374,
]
FACE_PAIRS = {61: 291, 78: 308, 70: 300, 105: 334, 107: 336, 33: 263, 133: 362, 159: 386, 145: 374}
# Upper-body pose: nose, shoulders, elbows, wrists, hips.
POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
POSE_PAIRS = {11: 12, 13: 14, 15: 16, 23: 24}

LHAND = [LHAND0 + i for i in range(21)]
RHAND = [RHAND0 + i for i in range(21)]
POSE = [POSE0 + i for i in POSE_IDX]
FACE = [FACE0 + i for i in FACE_IDX]
SELECTED = np.array(LHAND + RHAND + POSE + FACE)
N_SEL = len(SELECTED)  # 73

# Slices into the selected array.
SL_LH = slice(0, 21)
SL_RH = slice(21, 42)
SL_POSE = slice(42, 42 + len(POSE))
SL_FACE = slice(42 + len(POSE), N_SEL)


def _sel(global_idx: int) -> int:
    return int(np.where(SELECTED == global_idx)[0][0])


P_NOSE = _sel(POSE0 + 0)
P_LSHOULDER = _sel(POSE0 + 11)
P_RSHOULDER = _sel(POSE0 + 12)
P_MOUTH = (_sel(FACE0 + 13), _sel(FACE0 + 14))
WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8


def _mirror_perm() -> np.ndarray:
    """Permutation of selected points that swaps left/right body parts."""
    pairs: dict[int, int] = {}
    for a, b in zip(LHAND, RHAND, strict=True):
        pairs[a], pairs[b] = b, a
    for off, table in ((POSE0, POSE_PAIRS), (FACE0, FACE_PAIRS)):
        for a, b in table.items():
            pairs[off + a], pairs[off + b] = off + b, off + a
    return np.array([_sel(pairs.get(int(g), int(g))) for g in SELECTED])


MIRROR_PERM = _mirror_perm()
