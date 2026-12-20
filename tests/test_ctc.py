import json
from pathlib import Path

import numpy as np
import torch
import yaml

from data.manifest import read_manifest
from data.splits import make_split
from data.synthetic import write_dataset
from models.ctc import ctc_greedy, edit_distance, wer
from models.model import HeadConfig, ModelConfig, SignModel
from models.train import train
from models.train_ctc import stitch
from models.train_ctc import train as train_ctc


def test_greedy_decoding_collapses_repeats_and_blanks() -> None:
    frames = [0, 2, 2, 0, 2, 1, 1, 0, 0]  # blank, b, b, blank, b, a, a -> b b a
    lp = np.log(np.eye(3)[frames] * 0.98 + 0.01)
    assert ctc_greedy(lp) == [1, 1, 0]
    assert ctc_greedy(lp, length=3) == [1]


def test_wer() -> None:
    assert edit_distance([1, 2, 3], [1, 3]) == 1
    assert wer([[1, 2, 3], [4]], [[1, 2, 3], [5, 6]]) == 2 / 4


def test_stitch_adds_transitions_and_keeps_nan() -> None:
    a = np.zeros((5, 73, 2), np.float32)
    b = np.ones((4, 73, 2), np.float32)
    b[0, 0] = np.nan
    s = stitch([a, b], np.random.default_rng(0), gap=(3, 3))
    assert s.shape == (5 + 3 + 4, 73, 2)
    assert np.allclose(s[5:8, 1, 0], [0.25, 0.5, 0.75])
    assert np.isnan(s[5:8, 0, 0]).all()


def test_ctc_head_shape() -> None:
    enc = {"in_dim": 8, "d_model": 16, "n_layers": 1, "n_heads": 2}
    m = SignModel(ModelConfig.from_dict({"encoder": enc, "heads": []}))
    m.add_head(HeadConfig("c", "ctc", 5))
    out = m(torch.zeros(2, 10, 8), torch.ones(2, 10, dtype=torch.bool), "c")
    assert out.shape == (2, 10, 6)
    assert torch.allclose(out.exp().sum(-1), torch.ones(2, 10))


def test_ctc_training_runs_from_isolated_checkpoint(tmp_path: Path) -> None:
    manifest = write_dataset(tmp_path / "lm", classes=3, signers=5, reps=4)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(manifest), seed=0)))
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(yaml.safe_dump({"encoder": {"d_model": 32, "n_layers": 1, "n_heads": 2}}))
    base = {"seed": 0, "manifest": str(manifest), "split": str(split), "batch_size": 16}
    iso = train(
        {
            **base,
            "name": "iso",
            "model": str(model_cfg),
            "head": "syn",
            "max_len": 32,
            "epochs": 2,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "warmup_epochs": 1,
            "augment": False,
        },
        str(tmp_path / "runs"),
    )
    run = train_ctc(
        {
            **base,
            "name": "ctc",
            "init_from": str(iso / "best.pt"),
            "head": "syn_ctc",
            "max_len": 96,
            "train_sequences": 32,
            "epochs": 2,
            "lr": 1e-3,
            "clip_len": 16,
        },
        str(tmp_path / "runs"),
    )
    s = json.loads((run / "summary.json").read_text())
    assert 0.0 <= s["test"]["wer"] and "stitched" in s["data"]
