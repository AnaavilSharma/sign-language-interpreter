"""Continuous signing: train a CTC head on isolated clips stitched into sign sequences.

Usage: python -m models.train_ctc --config configs/experiment/isl_continuous.yaml
Each training sequence joins 2-5 random clips from the training signers with short interpolated
transitions (hands moving from one sign's end to the next sign's start). This teaches the model
to find sign boundaries without a pause; it is NOT natural continuous signing (co-articulation,
grammar), so its WER is reported as "stitched" and must be re-measured on real sentences.
The encoder starts from the isolated model (init_from) and keeps its label set.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data.augment import AugmentConfig, Augmenter
from data.manifest import load_landmarks, read_manifest
from data.preprocess import build_features, canonicalize, fit_length, normalize, select_points
from data.splits import apply_split
from models.ctc import ctc_greedy, wer
from models.model import ModelConfig, SignModel
from models.train import git_commit, load_encoder


def stitch(
    clips: list[np.ndarray], rng: np.random.Generator, gap: tuple[int, int] = (3, 7)
) -> np.ndarray:
    """Join (T, 73, 2) clips with linear transitions between the last and first visible poses."""
    parts = [clips[0]]
    for nxt in clips[1:]:
        a, b = parts[-1][-1], nxt[0]
        n = int(rng.integers(gap[0], gap[1] + 1))
        w = np.linspace(0, 1, n + 2)[1:-1, None, None]
        parts.append((1 - w) * a[None] + w * b[None])  # NaN where either end is missing
        parts.append(nxt)
    return np.concatenate(parts).astype(np.float32)


class StitchedDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        clips: list[np.ndarray],
        y: list[int],
        n: int,
        max_len: int,
        signs: tuple[int, int],
        clip_len: int,
        seed: int,
        augment: Augmenter | None,
        fixed: bool,
    ) -> None:
        self.clips, self.y, self.n, self.max_len = clips, y, n, max_len
        self.signs, self.clip_len, self.seed, self.augment = signs, clip_len, seed, augment
        self.fixed, self.epoch = fixed, 0  # fixed: same sequences every epoch (val/test)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, i, 0 if self.fixed else self.epoch])
        k = int(rng.integers(self.signs[0], self.signs[1] + 1))
        idx = rng.choice(len(self.clips), size=k, replace=len(self.clips) < k)
        parts = []
        for j in idx:
            c = self.clips[j].astype(np.float32)
            if len(c) > self.clip_len:  # keep sequences inside the window
                c = c[np.linspace(0, len(c) - 1, self.clip_len).round().astype(int)]
            parts.append(c)
        seq = stitch(parts, rng)
        if self.augment is not None:  # whole sequence, like one signer moving continuously
            seq = self.augment(seq)
        x, m = fit_length(*build_features(normalize(seq)), self.max_len)
        return torch.from_numpy(x), torch.from_numpy(m), torch.tensor([self.y[j] for j in idx])


def _collate(batch: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.stack([b[0] for b in batch])
    m = torch.stack([b[1] for b in batch])
    ys = [b[2] for b in batch]
    return x, m, torch.cat(ys) + 1, torch.tensor([len(t) for t in ys])  # +1: 0 is blank


@torch.no_grad()
def evaluate(model: SignModel, dl: DataLoader, head: str, device: str) -> dict[str, float]:
    model.eval()
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    for x, m, y, yl in dl:
        lp = model(x.to(device), m.to(device), head).cpu().numpy()
        lens = m.sum(1).tolist()
        ys = torch.split(y - 1, yl.tolist())
        for k in range(len(x)):
            hyps.append(ctc_greedy(lp[k], int(lens[k])))
            refs.append(ys[k].tolist())
    exact = sum(r == h for r, h in zip(refs, hyps, strict=True)) / max(len(refs), 1)
    return {"wer": wer(refs, hyps), "sentence_acc": exact}


def train(cfg: dict[str, Any], runs_dir: str = "runs") -> Path:
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    init = torch.load(cfg["init_from"], map_location="cpu")
    labels: list[str] = init["labels"]
    max_len = int(cfg["max_len"])
    mcfg: dict[str, Any] = {"encoder": {**init["model_config"]["encoder"], "max_len": max_len}}
    head = cfg["head"]
    mcfg["heads"] = [{"name": head, "type": "ctc", "num_classes": len(labels)}]
    model = SignModel(ModelConfig.from_dict(mcfg))
    load_encoder(model, init)
    model.to(device)

    samples = read_manifest(cfg["manifest"])
    root = Path(cfg["manifest"]).parent
    split = json.loads(Path(cfg["split"]).read_text())
    idx = {g: i for i, g in enumerate(labels)}
    signs = (int(cfg.get("min_signs", 2)), int(cfg.get("max_signs", 5)))
    clip_len = int(cfg.get("clip_len", 32))
    sizes = {"train": int(cfg["train_sequences"]), "val": 400, "test": 1000}
    ds = {}
    for p, n in sizes.items():
        part = [s for s in apply_split(samples, split, p) if s.gloss in idx]
        clips = [canonicalize(select_points(load_landmarks(root, s.path))) for s in part]
        aug = Augmenter(AugmentConfig(), seed) if p == "train" else None
        ds[p] = StitchedDataset(
            [c.astype(np.float16) for c in clips],
            [idx[s.gloss] for s in part],
            n,
            max_len,
            signs,
            clip_len,
            seed + {"train": 0, "val": 1, "test": 2}[p],
            aug,
            fixed=p != "train",
        )
    bs = int(cfg["batch_size"])
    dls = {
        p: DataLoader(d, bs, shuffle=p == "train", collate_fn=_collate, num_workers=0)
        for p, d in ds.items()
    }

    epochs = int(cfg["epochs"])
    opt = torch.optim.AdamW(model.parameters(), float(cfg["lr"]), weight_decay=0.05)
    steps = epochs * len(dls["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))
    )
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    run = Path(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg['name']}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({**cfg, "model_config": mcfg}))
    best, bad, patience = math.inf, 0, int(cfg.get("patience", 8))
    log = open(run / "metrics.csv", "w")
    log.write("epoch,train_loss,val_wer,val_sentence_acc,sec\n")
    for ep in range(epochs):
        ds["train"].epoch = ep
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, m, y, yl in dls["train"]:
            lp = model(x.to(device), m.to(device), head)  # (B, T, C)
            loss = loss_fn(lp.transpose(0, 1), y.to(device), m.sum(1).to(device), yl.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(x), n + len(x)
        v = evaluate(model, dls["val"], head, device)
        log.write(
            f"{ep},{tot / n:.4f},{v['wer']:.4f},{v['sentence_acc']:.4f},{time.time() - t0:.1f}\n"
        )
        log.flush()
        print(f"epoch {ep:3d} loss {tot / n:.3f} val_wer {v['wer']:.3f}")
        if v["wer"] < best:
            best, bad = v["wer"], 0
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
    log.close()
    model.load_state_dict(torch.load(run / "best.pt")["state_dict"])
    summary = {
        "name": cfg["name"],
        "init_from": cfg["init_from"],
        "seed": seed,
        "git_commit": git_commit(),
        "data": "stitched isolated clips (not natural continuous signing)",
        "signer_independent": split.get("signer_independent", False),
        "best_val_wer": best,
        "test": evaluate(model, dls["test"], head, device),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["test"]))
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args()
    print("run:", train(yaml.safe_load(Path(a.config).read_text()), a.runs_dir))


if __name__ == "__main__":
    main()
