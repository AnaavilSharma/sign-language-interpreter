"""Kaggle ASL import, ASL->ISL encoder initialisation, language registry."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from data import layout as L
from data.import_kaggle_asl import parquet_to_array
from data.manifest import read_manifest
from data.splits import make_split
from data.synthetic import write_dataset
from inference.languages import load_languages, load_recognizers
from models.export import export
from models.model import ModelConfig, SignModel
from models.train import load_encoder, train


def test_kaggle_parquet_to_543_layout(tmp_path: Path) -> None:
    rows = {"frame": [], "type": [], "landmark_index": [], "x": [], "y": [], "z": []}
    for frame in (20, 21):
        for kind, n in (("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)):
            for i in range(n):
                missing = kind == "left_hand" and frame == 21  # hand not seen: NaN rows
                rows["frame"].append(frame)
                rows["type"].append(kind)
                rows["landmark_index"].append(i)
                for c, v in (("x", 0.1 * i), ("y", frame), ("z", 0.0)):
                    rows[c].append(None if missing else v)
    p = tmp_path / "seq.parquet"
    pq.write_table(pa.table(rows), p)
    arr = parquet_to_array(p)
    assert arr.shape == (2, L.N_RAW, 3)
    assert arr[0, L.RHAND0 + 3, 0] == pytest.approx(0.3)
    assert arr[1, L.POSE0 + 11, 1] == 21
    assert np.isnan(arr[1, L.LHAND0 : L.LHAND0 + 21]).all()
    assert not np.isnan(arr[0, L.LHAND0 : L.LHAND0 + 21]).any()


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> dict:
    tmp = tmp_path_factory.mktemp("p2")
    manifest = write_dataset(tmp / "lm", classes=4, signers=5, reps=4)
    split = tmp / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(manifest), seed=0)))
    model_cfg = tmp / "model.yaml"
    model_cfg.write_text(yaml.safe_dump({"encoder": {"d_model": 32, "n_layers": 1, "n_heads": 2}}))
    base = {
        "seed": 0,
        "manifest": str(manifest),
        "split": str(split),
        "model": str(model_cfg),
        "max_len": 32,
        "batch_size": 16,
        "epochs": 3,
        "lr": 3e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 1,
        "patience": 5,
        "augment": True,
    }
    pre = train({**base, "name": "pre", "head": "asl_isolated"}, tmp / "runs")
    return {"tmp": tmp, "base": base, "pre": pre}


def test_encoder_init_from_pretrained(setup: dict) -> None:
    ck = torch.load(setup["pre"] / "best.pt")
    m = SignModel(ModelConfig.from_dict({**ck["model_config"], "heads": []}))
    load_encoder(m, ck)
    for k, v in m.encoder.state_dict().items():
        assert torch.equal(v, ck["state_dict"][f"encoder.{k}"])


def test_finetune_run_records_init(setup: dict) -> None:
    cfg = {
        **setup["base"],
        "name": "ft",
        "head": "isl_isolated",
        "init_from": str(setup["pre"] / "best.pt"),
        "freeze_encoder_epochs": 1,
    }
    run = train(cfg, setup["tmp"] / "runs")
    s = json.loads((run / "summary.json").read_text())
    assert s["init_from"].endswith("best.pt")


def test_finetune_rejects_incompatible_checkpoint(setup: dict) -> None:
    cfg = {
        **setup["base"],
        "name": "bad",
        "head": "isl_isolated",
        "max_len": 64,
        "init_from": str(setup["pre"] / "best.pt"),
    }  # pre-trained with 32-frame windows
    with pytest.raises(ValueError):
        train(cfg, setup["tmp"] / "runs")


def test_language_registry_loads_available_models(setup: dict) -> None:
    tmp = setup["tmp"]
    export(setup["pre"], tmp / "art_asl")
    assert (tmp / "art_asl/best.pt").exists()
    langs = tmp / "lang"
    langs.mkdir()
    (langs / "asl.yaml").write_text(
        yaml.safe_dump(
            {"language": "asl", "name": "American Sign Language", "artifact": str(tmp / "art_asl")}
        )
    )
    (langs / "isl.yaml").write_text(
        yaml.safe_dump(
            {"language": "isl", "name": "Indian Sign Language", "artifact": str(tmp / "missing")}
        )
    )
    (langs / "draft.yaml").write_text(yaml.safe_dump({"language": "bsl", "name": "BSL"}))
    found = load_languages(langs)
    assert [lang.code for lang in found] == ["asl", "isl"]
    recs, errors = load_recognizers(found)
    assert list(recs) == ["asl"] and list(errors) == ["isl"]


def test_kaggle_import_reads_zip_without_unzipping(tmp_path: Path) -> None:
    import subprocess
    import sys
    import zipfile

    rows = {
        "frame": [0, 0, 1],
        "type": ["right_hand", "pose", "right_hand"],
        "landmark_index": [0, 11, 0],
        "x": [0.5, 0.4, 0.6],
        "y": [0.5, 0.6, 0.5],
        "z": [0.0, 0.0, 0.0],
    }
    pq.write_table(pa.table(rows), tmp_path / "1.parquet")
    z = tmp_path / "asl-signs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(
            "train.csv",
            "path,participant_id,sequence_id,sign\n" "train_landmark_files/7/1.parquet,7,1,TV\n",
        )
        zf.write(tmp_path / "1.parquet", "train_landmark_files/7/1.parquet")
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "data.import_kaggle_asl",
            "--input",
            str(z),
            "--output",
            str(out),
            "--workers",
            "1",
        ],
        check=True,
        capture_output=True,
    )
    (s,) = read_manifest(out / "manifest.csv")
    assert (s.gloss, s.signer_id, s.n_frames) == ("tv", "kaggle_7", 2)


def test_clip_split_keeps_given_test_clips_and_is_disjoint() -> None:
    from data.manifest import Sample
    from data.splits import apply_split, clip_split

    ss = [Sample(f"s{i}", f"c/{i}.npz", "isl", "hello", "unknown", "x", "y", 10) for i in range(20)]
    sp = clip_split(ss, {"c/0.npz", "c/1.npz"})
    assert sp["signer_independent"] is False
    parts = {k: {s.path for s in apply_split(ss, sp, k)} for k in ("train", "val", "test")}
    assert parts["test"] == {"c/0.npz", "c/1.npz"}
    assert not parts["train"] & parts["val"] and not parts["train"] & parts["test"]
    assert sum(len(v) for v in parts.values()) == 20


def test_split_without_test_list_falls_back_to_stratified(tmp_path) -> None:
    from data.manifest import Sample
    from data.splits import _match_test_list

    ss = [
        Sample(f"{g}{i}", f"c/{g}/{i}.npz", "isl", g, "unknown", "x", "y", 9)
        for g in ("hello", "thanks")
        for i in range(20)
    ]
    test = _match_test_list(ss, [str(tmp_path / "missing*test*.csv")])
    assert {p.split("/")[1] for p in test} == {"hello", "thanks"}
    assert len(test) == 6


def test_adding_signs_never_moves_an_old_clip() -> None:
    from data.manifest import Sample
    from data.splits import clip_split, extend_clip_split, stratified_test

    ss = [
        Sample(f"{g}{i}", f"c/{g}/{i}.npz", "isl", g, "unknown", "x", "y", 9)
        for g in ("hello", "thanks", "again")
        for i in range(20)
    ]
    first = [s for s in ss if s.gloss != "again" and s.path != "c/hello/19.npz"]
    old = clip_split(first, stratified_test(first))
    new = extend_clip_split(old, ss)
    for k in ("train", "val", "test"):
        assert set(old[k]) <= set(new[k])
    assert "c/hello/19.npz" in new["train"]  # late clip of a known sign
    assert sum("again" in p for p in new["test"]) == 3
    assert len({*new["train"], *new["val"], *new["test"]}) == 60
    assert sum(len(new[k]) for k in ("train", "val", "test")) == 60
