"""Train one head on a landmark manifest with a signer-independent split.

Usage: python -m models.train --config configs/experiment/isl_isolated.yaml
Each run writes runs/<time>_<name>/: config.yaml, metrics.csv, summary.json, best.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from data import layout as L
from data.augment import Augmenter
from data.manifest import Sample, load_landmarks, read_manifest
from data.preprocess import (
    N_FEATURES,
    build_features,
    canonicalize,
    fit_length,
    normalize,
    select_points,
)
from data.splits import apply_split
from models.model import ModelConfig, SignModel

PARTS = {"face": L.SL_FACE, "pose": L.SL_POSE}


class LandmarkDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """Keeps canonical selected points in memory (~35 KB a clip); builds features per item."""

    def __init__(
        self,
        samples: list[Sample],
        root: Path,
        labels: list[str],
        max_len: int,
        augment: Augmenter | None = None,
        drop_parts: list[str] | None = None,
        canonical: bool = True,
    ) -> None:
        idx = {g: i for i, g in enumerate(labels)}
        self.items = [s for s in samples if s.gloss in idx]
        self.y = [idx[s.gloss] for s in self.items]
        self.pts = []
        for s in self.items:
            p = select_points(load_landmarks(root, s.path))
            p = canonicalize(p) if canonical else p
            for part in drop_parts or []:  # ablations: hide face or pose points entirely
                p[:, PARTS[part]] = np.nan
            self.pts.append(p.astype(np.float16))  # float16 halves memory for ~94k ASL clips
        self.max_len, self.augment = max_len, augment
        self.perturb: Callable[[np.ndarray], np.ndarray] | None = None  # robustness tests

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        pts = self.pts[i].astype(np.float32)
        if self.augment is not None:
            pts = self.augment(pts)
        if self.perturb is not None:
            pts = self.perturb(pts)
        x, m = fit_length(*build_features(normalize(pts)), self.max_len)
        return torch.from_numpy(x), torch.from_numpy(m), self.y[i]


def _seed_worker(_: int) -> None:
    """Give each DataLoader worker its own augmentation stream."""
    info = torch.utils.data.get_worker_info()
    aug = getattr(info.dataset, "augment", None) if info else None
    if aug is not None:
        aug.rng = np.random.default_rng(info.seed % 2**32)  # type: ignore[union-attr]


def load_encoder(model: SignModel, ckpt: dict[str, Any]) -> None:
    enc = {k[8:]: v for k, v in ckpt["state_dict"].items() if k.startswith("encoder.")}
    model.encoder.load_state_dict(enc)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate(model: SignModel, loader: DataLoader, head: str, device: str) -> dict[str, float]:
    model.eval()
    n = top1 = top5 = 0
    loss = 0.0
    for x, m, y in loader:
        x, m, y = x.to(device), m.to(device), y.to(device)
        logits = model(x, m, head)
        loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        k = min(5, logits.shape[1])
        top = logits.topk(k, -1).indices
        top1 += (top[:, 0] == y).sum().item()
        top5 += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    return {"loss": loss / max(n, 1), "top1": top1 / max(n, 1), "top5": top5 / max(n, 1)}


def train(cfg: dict[str, Any], runs_dir: str | Path = "runs") -> Path:
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifest = Path(cfg["manifest"])
    root = manifest.parent
    samples = read_manifest(manifest)
    split = json.loads(Path(cfg["split"]).read_text())
    parts = {p: apply_split(samples, split, p) for p in ("train", "val", "test")}
    labels = sorted({s.gloss for s in parts["train"]})
    max_len = int(cfg["max_len"])
    aug = Augmenter(seed=seed) if cfg.get("augment", True) else None
    ds = {
        p: LandmarkDataset(
            parts[p], root, labels, max_len, aug if p == "train" else None,
            cfg.get("drop_parts"), bool(cfg.get("canonicalize", True)),
        )  # fmt: skip
        for p in parts
    }

    counts = Counter(ds["train"].y)
    weights = [1.0 / counts[y] for y in ds["train"].y]
    bs = int(cfg["batch_size"])
    workers = int(cfg.get("num_workers", 0))
    train_dl = DataLoader(
        ds["train"],
        bs,
        sampler=WeightedRandomSampler(weights, len(weights)),
        num_workers=workers,
        worker_init_fn=_seed_worker,
        persistent_workers=workers > 0,
    )
    val_dl = DataLoader(ds["val"], bs)
    test_dl = DataLoader(ds["test"], bs)

    mcfg = yaml.safe_load(Path(cfg["model"]).read_text())
    mcfg["encoder"].update(in_dim=N_FEATURES, max_len=max_len, **cfg.get("encoder", {}))
    head = cfg["head"]
    mcfg["heads"] = [{"name": head, "type": "classification", "num_classes": len(labels)}]
    init = None
    if cfg.get("init_from"):  # e.g. ASL pre-trained encoder, fine-tuned here on ISL
        init = torch.load(cfg["init_from"], map_location="cpu")
        mcfg["encoder"] = init["model_config"]["encoder"]
        if mcfg["encoder"]["in_dim"] != N_FEATURES or mcfg["encoder"]["max_len"] < max_len:
            raise ValueError("init_from checkpoint was trained on different features or windows")
    model = SignModel(ModelConfig.from_dict(mcfg))
    if init is not None:
        load_encoder(model, init)
    model = model.to(device)
    freeze = int(cfg.get("freeze_encoder_epochs", 0)) if init is not None else 0

    epochs = int(cfg["epochs"])
    opt = torch.optim.AdamW(
        model.parameters(), float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    steps = epochs * max(1, len(train_dl))
    warm = int(cfg.get("warmup_epochs", 2)) * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, warm))
        * 0.5
        * (1 + math.cos(math.pi * min(1.0, s / steps))),
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    run = Path(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg['name']}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({**cfg, "model_config": mcfg}))
    best, bad, patience = -1.0, 0, int(cfg.get("patience", 10))
    train_at_best = 0.0
    with open(run / "metrics.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            ["epoch", "train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "lr", "sec"]
        )
        for ep in range(epochs):
            model.train()
            for p_ in model.encoder.parameters():  # train only the new head at first
                p_.requires_grad_(ep >= freeze)
            t0, tot, n, hit = time.time(), 0.0, 0, 0
            for x, m, y in train_dl:
                x, m, y = x.to(device), m.to(device), y.to(device)
                with torch.autocast(device, enabled=use_amp):
                    logits = model(x, m, head)
                    loss = loss_fn(logits, y)
                hit += int((logits.argmax(1) == y).sum())
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot, n = tot + loss.item() * len(y), n + len(y)
            v = evaluate(model, val_dl, head, device)
            log.writerow(
                [
                    ep,
                    round(tot / max(n, 1), 4),
                    round(hit / max(n, 1), 4),
                    round(v["loss"], 4),
                    round(v["top1"], 4),
                    round(v["top5"], 4),
                    f"{sched.get_last_lr()[0]:.2e}",
                    round(time.time() - t0, 1),
                ]
            )
            f.flush()
            print(
                f"epoch {ep:3d} train_loss {tot / max(n, 1):.3f} "
                f"train_top1 {hit / max(n, 1):.3f} val_top1 {v['top1']:.3f}"
            )
            if v["top1"] > best:
                best, bad, train_at_best = v["top1"], 0, hit / max(n, 1)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_config": mcfg,
                        "labels": labels,
                        "head": head,
                        "max_len": max_len,
                    },
                    run / "best.pt",
                )
            else:
                bad += 1
                if bad >= patience:
                    print(f"early stop at epoch {ep}")
                    break

    model.load_state_dict(torch.load(run / "best.pt")["state_dict"])
    summary = {
        "name": cfg["name"],
        "init_from": cfg.get("init_from"),
        "seed": seed,
        "git_commit": git_commit(),
        "device": device,
        "signer_independent": split.get("signer_independent", False),
        "n": {p: len(ds[p]) for p in ds},
        "num_classes": len(labels),
        "best_val_top1": best,
        # Train accuracy is on augmented clips, so a small gap is expected; a large one = overfit.
        "train_top1_at_best": round(train_at_best, 4),
        "overfit_gap": round(train_at_best - best, 4),
        "test": evaluate(model, test_dl, head, device),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["test"]))
    return run


def members(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """An ensemble config lists `members:`, each a set of overrides; a plain config is one run."""
    base = {k: v for k, v in cfg.items() if k != "members"}
    return [
        {**base, **m, "name": f"{cfg['name']}_{i}"} for i, m in enumerate(cfg.get("members", []))
    ] or [base]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args()
    for cfg in members(yaml.safe_load(Path(a.config).read_text())):
        print("run:", train(cfg, a.runs_dir))


if __name__ == "__main__":
    main()
