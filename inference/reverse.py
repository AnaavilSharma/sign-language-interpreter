"""Reverse channel: the hearing person's speech or text -> signs on screen.

Usage:
  python -m inference.reverse --text "Good morning Ravi, thank you"
  python -m inference.reverse --listen 4            (microphone; needs uv sync --extra speech)
  python -m inference.reverse --text "hello" --save hello.mp4
Signs come from assets/reference/<lang>/ (build it with python -m inference.reference).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from inference.reference import build, load
from inference.sign_player import compose, play, save
from inference.text_to_gloss import TextToGloss


def refresh(lang: str) -> None:
    """Rebuild the reference library when the language's model is newer than it."""
    cfg_path = Path(f"configs/lang/{lang}.yaml")
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    card = Path(cfg.get("artifact", "-")) / "card.json"
    index = Path(f"assets/reference/{lang}/index.json")
    src = cfg.get("reference_from")
    if src and card.exists() and Path(src).exists():
        if not index.exists() or index.stat().st_mtime < card.stat().st_mtime:
            build(src, str(card.parent), str(index.parent))


def add_typed(library: dict[str, np.ndarray], typed: dict[str, str]) -> dict[str, np.ndarray]:
    """Everyday words (configs/lang `typed:`) that show the sign of a differently named label."""
    return library | {w: library[g] for w, g in typed.items() if g in library}


class Reverse:
    def __init__(self, lang: str = "isl", use_llm: bool = True) -> None:
        refresh(lang)
        cfg_path = Path(f"configs/lang/{lang}.yaml")
        cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        self.library = add_typed(load(f"assets/reference/{lang}"), cfg.get("typed") or {})
        self.letters = load(f"assets/reference/{lang}/letters")
        self.t2g = TextToGloss(set(self.library), use_llm=use_llm)

    def __call__(self, text: str) -> tuple[list[str], list[np.ndarray]]:
        plan, _ = self.t2g.convert(text)
        return plan, compose(plan, self.library, self.letters)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--listen", type=float, help="record this many seconds from the microphone")
    ap.add_argument("--lang", default="isl")
    ap.add_argument("--save", help="write an mp4 instead of opening a window")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    text = a.text or ""
    if a.listen:
        from inference.stt import record, transcribe

        text = transcribe(record(a.listen))
        print("heard:", text)
    rev = Reverse(a.lang, use_llm=not a.no_llm)
    if not rev.library:
        raise SystemExit(
            f"no reference signs in assets/reference/{a.lang}; run inference.reference"
        )
    plan, frames = rev(text)
    print("signs:", plan)
    if a.save:
        save(frames, a.save)
        print("saved", a.save)
    elif frames:
        play(frames)


if __name__ == "__main__":
    main()
