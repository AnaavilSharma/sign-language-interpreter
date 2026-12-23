"""Synthetic landmark data -> train -> ONNX export -> live pipeline over a continuous stream."""

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from data.manifest import read_manifest
from data.splits import make_split
from data.synthetic import generate_clip, make_signers, write_dataset
from inference.pipeline import LiveRecognizer, OnnxClassifier
from models.export import export, load_checkpoint
from models.train import train


def test_full_pipeline(tmp_path: Path) -> None:
    manifest = write_dataset(tmp_path / "lm", classes=4, signers=5, reps=6)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(manifest), seed=0)))
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(yaml.safe_dump({"encoder": {"d_model": 32, "n_layers": 1, "n_heads": 2}}))
    cfg = {
        "name": "t",
        "seed": 0,
        "manifest": str(manifest),
        "split": str(split),
        "model": str(model_cfg),
        "head": "syn",
        "max_len": 32,
        "batch_size": 16,
        "epochs": 12,
        "lr": 3e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 1,
        "patience": 12,
        "augment": False,
    }
    run = train(cfg, tmp_path / "runs")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["signer_independent"] and summary["test"]["top1"] >= 0.75

    card = export(run, tmp_path / "art")
    assert card["int8_drop_points"] <= 1.0

    # ONNX output matches PyTorch.
    model, ck = load_checkpoint(run / "best.pt")
    x = torch.randn(2, 32, model.cfg.encoder.in_dim)
    m = torch.ones(2, 32, dtype=torch.bool)
    m[1, 20:] = False
    ref = model(x, m, "syn").softmax(-1).detach().numpy()
    got = ort.InferenceSession(str(tmp_path / "art/model.onnx")).run(
        None, {"x": x.numpy(), "mask": m.numpy()}
    )[0]
    assert np.allclose(ref, got, atol=1e-4)

    # Two runs export as one model that averages their probabilities.
    shutil.copytree(run, tmp_path / "run2")
    ck["state_dict"] = {k: v * 0.9 for k, v in ck["state_dict"].items()}
    torch.save(ck, tmp_path / "run2/best.pt")
    other, _ = load_checkpoint(tmp_path / "run2/best.pt")
    ref2 = other(x, m, "syn").softmax(-1).detach().numpy()
    assert not np.allclose(ref, ref2, atol=1e-3)
    export(run, tmp_path / "art2", [tmp_path / "run2"])
    avg = ort.InferenceSession(str(tmp_path / "art2/model.onnx")).run(
        None, {"x": x.numpy(), "mask": m.numpy()}
    )[0]
    assert np.allclose((ref + ref2) / 2, avg, atol=1e-4)

    # Continuous stream from an unseen signer: 3 signs with rests between.
    rng = np.random.default_rng(1)
    signer = make_signers(9, seed=123)[8]
    classes = [0, 2, 1]
    stream = np.concatenate([generate_clip(c, signer, rng, pad=12) for c in classes])
    rec = LiveRecognizer(OnnxClassifier(tmp_path / "art"), threshold=0.0)
    got_labels = []
    for i, f in enumerate(stream):
        r = rec.push(f, now_s=i / 30)
        if r.accepted:
            got_labels.append(r.accepted.label)
            assert r.model_ms < 50
    assert len(got_labels) == 3
    labels = ck["labels"]
    assert sum(g == labels[c] for g, c in zip(got_labels, classes, strict=True)) >= 2
