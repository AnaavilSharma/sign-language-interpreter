import json

import numpy as np
import pytest
import torch
import yaml

from data.manifest import read_manifest
from data.splits import make_split
from data.synthetic import write_dataset
from models.evaluate_suite import macro_f1, perturbations, report, run_suite, wilson
from models.model import ENCODER_TYPES, EncoderConfig, HeadConfig, ModelConfig, SignModel


@pytest.mark.parametrize("kind", list(ENCODER_TYPES))
def test_every_encoder_kind_ignores_padding(kind) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(EncoderConfig(in_dim=10, max_len=20, d_model=16, n_layers=2, n_heads=2,
                                    kind=kind), [HeadConfig("h", "classification", 3)])  # fmt: skip
    model = SignModel(cfg).eval()
    x = torch.randn(1, 20, 10)
    m = torch.zeros(1, 20, dtype=torch.bool)
    m[:, :12] = True
    x2 = x.clone()
    x2[:, 12:] = 99.0  # garbage in the padding must not change the answer
    assert torch.allclose(model(x, m, "h"), model(x2, m, "h"), atol=1e-4)


def test_metrics() -> None:
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(26, 27)
    assert lo < 26 / 27 < hi and 0.8 < lo
    assert macro_f1([0, 1, 1], [0, 1, 1], 2) == 1.0
    assert macro_f1([0, 0], [1, 1], 2) == 0.0


def test_perturbations_keep_shape_or_halve_frames() -> None:
    p = np.random.default_rng(0).random((30, 73, 2)).astype(np.float32)
    for name, f in perturbations().items():
        q = f(p.copy())
        assert q.shape[1:] == (73, 2)
        assert len(q) == (15 if name == "half_frame_rate" else 30)


def test_suite_runs_end_to_end(tmp_path) -> None:
    manifest = write_dataset(tmp_path / "lm", classes=3, signers=5, reps=3)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(manifest), seed=0)))
    mcfg = tmp_path / "model.yaml"
    mcfg.write_text(yaml.safe_dump({"encoder": {"d_model": 16, "n_layers": 2, "n_heads": 2}}))
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({
        "name": "t", "seed": 0, "manifest": str(manifest), "split": str(split), "model": str(mcfg),
        "head": "syn", "max_len": 32, "batch_size": 16, "epochs": 1, "lr": 3e-3,
        "weight_decay": 0.01, "warmup_epochs": 1, "augment": False}))  # fmt: skip
    suite = {"name": "t", "base": str(base), "variants": [
        {"name": "ours", "group": "ours", "about": "x", "robustness": True},
        {"name": "b1", "group": "baseline", "about": "y", "set": {"encoder": {"kind": "bigru"}}},
        {"name": "nf", "group": "ablation", "about": "z", "set": {"drop_parts": ["face"]}},
    ]}  # fmt: skip
    res = run_suite(suite, str(tmp_path / "runs"))
    assert set(res["variants"]) == {"ours", "b1", "nf"}
    assert "hands_lost_20pct" in res["variants"]["ours"]["robustness"]
    md = report(res)
    assert "## Baselines" in md and "## Robustness (ours)" in md and "NOT signer" not in md
