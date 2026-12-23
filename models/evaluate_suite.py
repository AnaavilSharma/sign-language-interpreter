"""Phase 7 evaluation: baselines, ablations and robustness on one dataset and split, one report.

Usage: python -m models.evaluate_suite --config configs/eval/include_suite.yaml
Writes reports/<name>/results.json and docs/EVALUATION.md (or --report PATH).

Every variant uses the same split, seed and training budget, so differences come from the
variant. Small test sets give wide intervals: the Wilson 95% interval is reported with every
accuracy so that a 2-point difference on 27 clips is not mistaken for a real one.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data import layout as L
from data.manifest import read_manifest
from data.preprocess import canonicalize, mirror
from data.splits import apply_split
from models.model import ModelConfig, SignModel
from models.train import LandmarkDataset, train

Perturb = Callable[[np.ndarray], np.ndarray]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def macro_f1(y: list[int], p: list[int], n_cls: int) -> float:
    f1 = []
    for c in range(n_cls):
        tp = sum(1 for a, b in zip(y, p, strict=True) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p, strict=True) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p, strict=True) if a == c and b != c)
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else 0.0


def perturbations(seed: int = 0) -> dict[str, Perturb]:
    """Conditions a help desk actually sees. Applied to canonical points before normalising."""
    rng = np.random.default_rng(seed)

    def noise(s: float) -> Perturb:
        return lambda p: p + rng.normal(0, s, p.shape).astype(np.float32)

    def drop_hand_frames(frac: float) -> Perturb:
        def f(p: np.ndarray) -> np.ndarray:
            p = p.copy()
            hit = rng.random(len(p)) < frac
            p[hit, L.SL_LH] = np.nan
            p[hit, L.SL_RH] = np.nan
            return p

        return f

    def scale(k: float) -> Perturb:  # signer further from the camera
        return lambda p: (p - 0.5) * k + 0.5

    def hips_hidden(p: np.ndarray) -> np.ndarray:  # seated at a desk
        p = p.copy()
        p[:, [L._sel(L.POSE0 + 23), L._sel(L.POSE0 + 24)]] = np.nan
        return p

    def sitting_close(p: np.ndarray) -> np.ndarray:  # body fills the frame, resting hands leave it
        p = (p - 0.5) * 1.8 + 0.5
        p[p[..., 1] > 1.0] = np.nan
        return hips_hidden(p)

    return {
        "clean": lambda p: p,
        "noise_0.005": noise(0.005),
        "noise_0.015": noise(0.015),
        "half_frame_rate": lambda p: p[::2],
        "hands_lost_20pct": drop_hand_frames(0.2),
        "further_away_x0.6": scale(0.6),
        "hips_hidden": hips_hidden,
        "sitting_close": sitting_close,
        "left_handed_signer": mirror,
    }


@torch.no_grad()
def predict(model: SignModel, ds: LandmarkDataset, head: str) -> tuple[list[int], list[list[int]]]:
    model.eval()
    ys, tops = [], []
    for x, m, y in DataLoader(ds, 64):
        logits = model(x, m, head)
        tops += logits.topk(min(5, logits.shape[1]), -1).indices.tolist()
        ys += y.tolist()
    return ys, tops


def scores(ys: list[int], tops: list[list[int]], n_cls: int) -> dict[str, Any]:
    n = len(ys)
    k1 = sum(t[0] == y for y, t in zip(ys, tops, strict=True))
    k5 = sum(y in t for y, t in zip(ys, tops, strict=True))
    lo, hi = wilson(k1, n)
    f1 = macro_f1(ys, [t[0] for t in tops], n_cls)
    return {"n": n, "top1": k1 / max(n, 1), "top1_ci95": [round(lo, 3), round(hi, 3)],
            "top5": k5 / max(n, 1), "macro_f1": f1}  # fmt: skip


def latency_ms(model: SignModel, head: str, max_len: int, reps: int = 50) -> float:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # one CPU thread, the cheapest laptop case
    x = torch.randn(1, max_len, model.cfg.encoder.in_dim)
    m = torch.ones(1, max_len, dtype=torch.bool)
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(x, m, head)
        t = time.perf_counter()
        for _ in range(reps):
            model(x, m, head)
    torch.set_num_threads(threads)
    return (time.perf_counter() - t) / reps * 1000


def load(run: Path) -> tuple[SignModel, dict[str, Any]]:
    ck = torch.load(run / "best.pt", map_location="cpu")
    model = SignModel(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["state_dict"])
    return model, ck


def evaluate_run(run: Path, base: dict[str, Any], robust: bool) -> dict[str, Any]:
    model, ck = load(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    manifest = Path(base["manifest"])
    samples = read_manifest(manifest)
    split = json.loads(Path(base["split"]).read_text())
    test = apply_split(samples, split, "test")
    ds = LandmarkDataset(test, manifest.parent, ck["labels"], ck["max_len"], None,
                         cfg.get("drop_parts"), bool(cfg.get("canonicalize", True)))  # fmt: skip
    n_cls = len(ck["labels"])
    ys, tops = predict(model, ds, ck["head"])
    out: dict[str, Any] = {
        "run": str(run),
        "test": scores(ys, tops, n_cls),
        "params": sum(p.numel() for p in model.parameters()),
        "latency_ms_1thread": round(latency_ms(model, ck["head"], ck["max_len"]), 2),
        "summary": json.loads((run / "summary.json").read_text()),
    }
    conf = Counter(
        (ck["labels"][y], ck["labels"][t[0]]) for y, t in zip(ys, tops, strict=True) if t[0] != y
    )
    out["confusions"] = [[a, b, n] for (a, b), n in conf.most_common(10)]
    if robust:
        out["robustness"] = {}
        for name, f in perturbations().items():
            # The app picks the dominant hand from the disturbed points, so do that here too.
            ds.perturb = (lambda p, f=f: canonicalize(f(p))) if cfg.get("canonicalize", True) else f
            out["robustness"][name] = scores(*predict(model, ds, ck["head"]), n_cls)
        ds.perturb = None
    return out


def run_suite(suite: dict[str, Any], runs_dir: str = "runs") -> dict[str, Any]:
    base = yaml.safe_load(Path(suite["base"]).read_text())
    base.update(suite.get("overrides", {}))
    results: dict[str, Any] = {"suite": suite["name"], "base": suite["base"], "variants": {}}
    for v in suite["variants"]:
        cfg = {**base, **v.get("set", {}), "name": f"{suite['name']}_{v['name']}"}
        t0 = time.time()
        run = train(cfg, runs_dir)
        r = evaluate_run(run, base, robust=bool(v.get("robustness")))
        r.update(
            group=v["group"], about=v["about"], train_minutes=round((time.time() - t0) / 60, 1)
        )
        results["variants"][v["name"]] = r
        print(f"== {v['name']}: test top-1 {r['test']['top1']:.3f} {r['test']['top1_ci95']}")
    return results


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(res: dict[str, Any]) -> str:
    vs = res["variants"]
    first = next(iter(vs.values()))["summary"]
    lines = [
        f"# Evaluation: {res['suite']}",
        "",
        "Generated by `python -m models.evaluate_suite`; do not edit by hand.",
        "",
        f"Data: `{res['base']}`, {first['num_classes']} signs, "
        f"train/val/test clips {first['n']['train']}/{first['n']['val']}/{first['n']['test']}. "
        f"Split is {'signer-independent' if first['signer_independent'] else 'by clip, NOT signer-independent'}. "  # noqa: E501
        "One seed per variant; intervals are Wilson 95% on test top-1.",
        "",
        "How to read this: where two intervals overlap, the test set cannot tell the variants "
        "apart, so treat the difference as noise until it holds on a larger, signer-independent "
        "test set and over several seeds.",
        "",
    ]
    for group, title in (("ours", "Main model"), ("baseline", "Baselines"),
                         ("ablation", "Ablations")):  # fmt: skip
        rows = [(k, v) for k, v in vs.items() if v["group"] == group]
        if not rows:
            continue
        lines += [f"## {title}", "",
                  "| Variant | What changes | Test top-1 (95% CI) | Top-5 | Macro-F1 | Params | "
                  "CPU ms/window (1 thread) | Val top-1 | Train top-1 | Train min |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for k, v in rows:
            t, s = v["test"], v["summary"]
            ci = f"{_pct(t['top1'])} ({_pct(t['top1_ci95'][0])}–{_pct(t['top1_ci95'][1])})"
            lines.append(
                f"| {k} | {v['about']} | {ci} | {_pct(t['top5'])} | {t['macro_f1']:.3f} | "
                f"{v['params'] / 1e6:.2f}M | {v['latency_ms_1thread']} | "
                f"{_pct(s['best_val_top1'])} | {_pct(s['train_top1_at_best'])} | "
                f"{v['train_minutes']} |"
            )
        lines.append("")
    for k, v in vs.items():
        if "robustness" in v:
            lines += [f"## Robustness ({k})", "",
                      "| Condition | Test top-1 (95% CI) | Top-5 |", "|---|---|---|"]  # fmt: skip
            for c, t in v["robustness"].items():
                lines.append(
                    f"| {c} | {_pct(t['top1'])} ({_pct(t['top1_ci95'][0])}–"
                    f"{_pct(t['top1_ci95'][1])}) | {_pct(t['top5'])} |"
                )
            lines += ["", f"## Most common mistakes ({k})", ""]
            lines += [f"- {a} read as {b}: {n}" for a, b, n in v["confusions"]] or ["- none"]
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", default="docs/EVALUATION.md")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    suite = yaml.safe_load(Path(a.config).read_text())
    res = run_suite(suite, a.runs)
    out = Path("reports") / suite["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    Path(a.report).write_text(report(res))
    print(f"report: {a.report}")


if __name__ == "__main__":
    main()
