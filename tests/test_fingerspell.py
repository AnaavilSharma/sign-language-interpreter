import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from data import layout as L
from data.import_kaggle_fingerspell import import_file, wide_to_array
from data.manifest import Sample, append_samples, read_manifest, save_landmarks
from data.splits import make_split
from data.synthetic import generate_clip, make_signers
from models.train_fingerspell import train


def test_wide_parquet_import(tmp_path: Path) -> None:
    cols = {"sequence_id": [7, 7, 7, 9], "frame": [1, 0, 2, 0]}
    cols["x_right_hand_0"] = [0.1, 0.0, 0.2, 0.5]
    cols["y_right_hand_0"] = [1.0, 1.0, 1.0, 1.0]
    cols["x_face_10"] = [None, 0.3, None, 0.3]
    f = tmp_path / "123.parquet"
    pq.write_table(pa.table(cols), f)
    meta = {7: {"phrase": "Hi Bob", "participant_id": "p1"}}
    rows = import_file(f, meta, tmp_path / "out")
    assert [(r.gloss, r.signer_id, r.n_frames) for r in rows] == [("hi bob", "p1", 3)]
    arr = np.load(tmp_path / "out" / rows[0].path)["landmarks"]
    assert np.allclose(arr[:, L.RHAND0, 0], [0.0, 0.1, 0.2])  # sorted by frame
    assert np.isnan(arr[1, L.FACE0 + 10, 0]) and not np.isnan(arr[0, L.FACE0 + 10, 0])
    assert wide_to_array({}, 2).shape == (2, L.N_RAW, 3)


def test_fingerspell_training_reports_cer(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    out = tmp_path / "lm"
    for sg in make_signers(5):
        for k, phrase in enumerate(["ab", "ba", "abc", "cab"] * 2):
            rel = f"{sg.sid}/{k}.npz"
            save_landmarks(out, rel, generate_clip(k % 4, sg, rng))
            rows.append(Sample(f"{sg.sid}{k}", rel, "asl", phrase, sg.sid, "syn", "n/a", 40))
    append_samples(out / "manifest.csv", rows)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(out / "manifest.csv"))))
    mcfg = tmp_path / "m.yaml"
    mcfg.write_text(yaml.safe_dump({"encoder": {"d_model": 32, "n_layers": 1, "n_heads": 2}}))
    run = train(
        {"name": "fs", "manifest": str(out / "manifest.csv"), "split": str(split),
         "model": str(mcfg), "head": "fs", "max_len": 64, "batch_size": 8, "epochs": 2,
         "lr": 1e-3},
        str(tmp_path / "runs"),
    )  # fmt: skip
    s = json.loads((run / "summary.json").read_text())
    assert s["chars"] == "abc" and s["test"]["cer"] >= 0
