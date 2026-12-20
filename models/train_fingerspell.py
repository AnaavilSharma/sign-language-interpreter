"""Fingerspelling: CTC over characters on phrase-level clips (Kaggle asl-fingerspelling).

Usage: python -m models.train_fingerspell --config configs/experiment/asl_fingerspell.yaml
Metric: character error rate (CER) on the signer-independent test split. The character set is
built from the training phrases and stored in the checkpoint. ISL fingerspelling comes from
isolated letter clips instead and is trained with models/train_ctc.py (letters as glosses).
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
from models.ctc import ctc_greedy, wer
from models.model import ModelConfig, SignModel
from models.train import git_commit, load_encoder


class PhraseDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self, samples: list[Sample], root: Path, chars: str, max_len: int, aug: Augmenter | None
    ) -> None:
        idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 is the CTC blank
        self.items = [
            (canonicalize(select_points(load_landmarks(root, s.path))).astype(np.float16),
             [idx[c] for c in s.gloss if c in idx])
            for s in samples
        ]  # fmt: skip
        self.max_len, self.aug = max_len, aug

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pts, y = self.items[i]
        p = pts.astype(np.float32)
        if self.aug is not None:
            p = self.aug(p)
        x, m = fit_length(*build_features(normalize(p)), self.max_len)
        return torch.from_numpy(x), torch.from_numpy(m), torch.tensor(y)


def _collate(batch: list) -> tuple[torch.Tensor, ...]:
    ys = [b[2] for b in batch]
    return (torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch]),
            torch.cat(ys), torch.tensor([len(y) for y in ys]))  # fmt: skip


@torch.no_grad()
def evaluate(model: SignModel, dl: DataLoader, head: str, device: str) -> dict[str, float]:
    model.eval()
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    for x, m, y, yl in dl:
        lp = model(x.to(device), m.to(device), head).cpu().numpy()
        for k, ref in enumerate(torch.split(y, yl.tolist())):
            hyps.append(ctc_greedy(lp[k], int(m[k].sum())))
            refs.append((ref - 1).tolist())
    return {"cer": wer(refs, hyps)}  # edit distance over characters


def train(cfg: dict[str, Any], runs_dir: str = "runs") -> Path:
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = read_manifest(cfg["manifest"])
    root = Path(cfg["manifest"]).parent
    split = json.loads(Path(cfg["split"]).read_text())
    parts = {p: apply_split(samples, split, p) for p in ("train", "val", "test")}
    chars = "".join(sorted({c for s in parts["train"] for c in s.gloss}))
    max_len = int(cfg["max_len"])
    head = cfg["head"]
    if cfg.get("init_from"):
        init = torch.load(cfg["init_from"], map_location="cpu")
        enc = {**init["model_config"]["encoder"], "max_len": max_len}
    else:
        init, enc = None, yaml.safe_load(Path(cfg["model"]).read_text())["encoder"]
        enc = {**enc, "in_dim": N_FEATURES, "max_len": max_len}
    mcfg: dict[str, Any] = {
        "encoder": enc,
        "heads": [{"name": head, "type": "ctc", "num_classes": len(chars)}],
    }
    model = SignModel(ModelConfig.from_dict(mcfg))
    if init is not None:
        load_encoder(model, init)
    model.to(device)
    aug = Augmenter(AugmentConfig(), seed) if cfg.get("augment", True) else None
    bs = int(cfg["batch_size"])
    dls = {
        p: DataLoader(
            PhraseDataset(parts[p], root, chars, max_len, aug if p == "train" else None),
            bs, shuffle=p == "train", collate_fn=_collate,
        )
        for p in parts
    }  # fmt: skip
    epochs = int(cfg["epochs"])
    opt = torch.optim.AdamW(model.parameters(), float(cfg["lr"]), weight_decay=0.05)
    steps = epochs * max(1, len(dls["train"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))
    )
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    run = Path(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg['name']}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({**cfg, "model_config": mcfg}))
    best, bad, patience = math.inf, 0, int(cfg.get("patience", 8))
    with open(run / "metrics.csv", "w") as log:
        log.write("epoch,train_loss,val_cer,sec\n")
        for ep in range(epochs):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, m, y, yl in dls["train"]:
                lp = model(x.to(device), m.to(device), head)
                loss = loss_fn(lp.transpose(0, 1), y.to(device), m.sum(1).to(device), yl.to(device))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, n = tot + loss.item() * len(x), n + len(x)
            v = evaluate(model, dls["val"], head, device)
            log.write(f"{ep},{tot / max(n, 1):.4f},{v['cer']:.4f},{time.time() - t0:.1f}\n")
            log.flush()
            print(f"epoch {ep:3d} loss {tot / max(n, 1):.3f} val_cer {v['cer']:.3f}")
            if v["cer"] < best:
                best, bad = v["cer"], 0
                torch.save({"state_dict": model.state_dict(), "model_config": mcfg,
                            "labels": list(chars), "head": head, "max_len": max_len},
                           run / "best.pt")  # fmt: skip
            else:
                bad += 1
                if bad >= patience:
                    print(f"early stop at epoch {ep}")
                    break
    model.load_state_dict(torch.load(run / "best.pt")["state_dict"])
    summary = {
        "name": cfg["name"],
        "seed": seed,
        "git_commit": git_commit(),
        "signer_independent": split.get("signer_independent", False),
        "n": {p: len(parts[p]) for p in parts},
        "chars": chars,
        "best_val_cer": best,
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
