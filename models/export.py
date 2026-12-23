"""Export a trained head to ONNX, quantise to int8, and check accuracy and CPU latency.

Usage: python -m models.export --run runs/<run> [runs/<run> ...] [--out artifacts/<language>/<head>]
Several runs become one ONNX model that averages their probabilities.
Writes model.onnx, model.int8.onnx, best.pt, labels.json and card.json. Exits 1 if int8 loses
more than 1 point of top-1 accuracy on the test split.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic

from data.manifest import read_manifest
from data.splits import apply_split
from models.model import ExportWrapper, ModelConfig, SignModel
from models.train import LandmarkDataset


def load_checkpoint(path: Path) -> tuple[SignModel, dict]:
    ck = torch.load(path, map_location="cpu")
    model = SignModel(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def onnx_accuracy(sess: ort.InferenceSession, ds: LandmarkDataset) -> float:
    if len(ds) == 0:
        return float("nan")
    hits = 0
    for i in range(len(ds)):
        x, m, y = ds[i]
        p = sess.run(None, {"x": x[None].numpy(), "mask": m[None].numpy()})[0]
        hits += int(p.argmax() == y)
    return hits / len(ds)


def latency_ms(sess: ort.InferenceSession, max_len: int, in_dim: int, n: int = 200) -> float:
    x = np.random.randn(1, max_len, in_dim).astype(np.float32)
    m = np.ones((1, max_len), bool)
    for _ in range(10):
        sess.run(None, {"x": x, "mask": m})
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"x": x, "mask": m})
    return (time.perf_counter() - t0) / n * 1000


def session(path: Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Average(torch.nn.Module):
    def __init__(self, models: list[torch.nn.Module]) -> None:
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x, mask) for m in self.models]).mean(0)


def export(run: Path, out: Path | None = None, more: list[Path] | None = None) -> dict:
    model, ck = load_checkpoint(run / "best.pt")
    models: list[torch.nn.Module] = [ExportWrapper(model, ck["head"])]
    for r in more or []:
        other, ck2 = load_checkpoint(r / "best.pt")
        if (ck2["labels"], ck2["max_len"]) != (ck["labels"], ck["max_len"]):
            raise ValueError(f"{r} has different labels or window length from {run}")
        models.append(ExportWrapper(other, ck2["head"]))
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    head, max_len = ck["head"], ck["max_len"]
    in_dim = ck["model_config"]["encoder"]["in_dim"]
    out = out or Path("artifacts") / head
    out.mkdir(parents=True, exist_ok=True)

    fp32, int8 = out / "model.onnx", out / "model.int8.onnx"
    x = torch.zeros(1, max_len, in_dim)
    m = torch.ones(1, max_len, dtype=torch.bool)
    torch.onnx.export(
        Average(models).eval() if more else models[0],
        (x, m),
        str(fp32),
        input_names=["x", "mask"],
        output_names=["probs"],
        dynamic_axes={"x": {0: "b"}, "mask": {0: "b"}, "probs": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    manifest = Path(cfg["manifest"])
    split = json.loads(Path(cfg["split"]).read_text())
    test = apply_split(read_manifest(manifest), split, "test")
    ds = LandmarkDataset(test, manifest.parent, ck["labels"], max_len)
    s32, s8 = session(fp32), session(int8)
    acc32, acc8 = onnx_accuracy(s32, ds), onnx_accuracy(s8, ds)
    card = {
        "head": head,
        "labels": len(ck["labels"]),
        "max_len": max_len,
        "in_dim": in_dim,
        "train_run": str(run),
        "ensemble_with": [str(r) for r in more or []],
        "summary": json.loads((run / "summary.json").read_text()),
        "test_top1_fp32_onnx": acc32,
        "test_top1_int8_onnx": acc8,
        "int8_drop_points": round((acc32 - acc8) * 100, 2),
        "latency_ms_1thread_fp32": round(latency_ms(s32, max_len, in_dim), 2),
        "latency_ms_1thread_int8": round(latency_ms(s8, max_len, in_dim), 2),
        "size_mb_fp32": round(fp32.stat().st_size / 1e6, 2),
        "size_mb_int8": round(int8.stat().st_size / 1e6, 2),
    }
    shutil.copy(run / "best.pt", out / "best.pt")  # stable path for init_from in fine-tuning
    (out / "labels.json").write_text(json.dumps(ck["labels"], indent=2) + "\n")
    (out / "card.json").write_text(json.dumps(card, indent=2) + "\n")
    return card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+", type=Path)
    ap.add_argument("--out")
    a = ap.parse_args()
    card = export(a.run[0], Path(a.out) if a.out else None, a.run[1:])
    print(json.dumps({k: v for k, v in card.items() if k != "summary"}, indent=2))
    if card["int8_drop_points"] > 1.0:
        raise SystemExit(
            "int8 model loses more than 1 point of top-1: keep fp32 (see DECISIONS.md)"
        )


if __name__ == "__main__":
    main()
