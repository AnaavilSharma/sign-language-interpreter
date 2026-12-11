"""Language registry: every configs/lang/*.yaml with an exported model becomes selectable."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from inference.pipeline import LiveRecognizer, OnnxClassifier

log = logging.getLogger(__name__)


@dataclass
class Language:
    code: str
    name: str
    artifact: Path


def load_languages(cfg_dir: str | Path = "configs/lang") -> list[Language]:
    out = []
    for p in sorted(Path(cfg_dir).glob("*.yaml")):
        c = yaml.safe_load(p.read_text())
        if c.get("artifact"):
            out.append(Language(c["language"], c["name"], Path(c["artifact"])))
    return out


def load_recognizers(
    langs: list[Language], int8: bool = True, threshold: float = 0.5
) -> tuple[dict[str, LiveRecognizer], dict[str, str]]:
    """Loads and warms every language that has a model; returns (recognizers, load errors)."""
    recs: dict[str, LiveRecognizer] = {}
    errors: dict[str, str] = {}
    for lang in langs:
        try:
            clf = OnnxClassifier(lang.artifact, int8=int8)
            clf.warm_up()  # demo mode: switching languages is instant, first sign is not slow
            recs[lang.code] = LiveRecognizer(clf, threshold=threshold)
        except Exception as e:  # one missing model must not take the others down
            errors[lang.code] = f"{type(e).__name__}: {e}"
            log.warning("language %s not loaded: %s", lang.code, errors[lang.code])
    return recs, errors
